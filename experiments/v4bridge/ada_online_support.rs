// Narrow adapter compiled inside the pinned verifier module. No changes to verifier/policy.
use super::{prepare_policy_inputs, verify_plain_proof};
use anyhow::{Context, Result, ensure};
use pearl_blake3::MerkleTree;
use plonky2_maybe_rayon::*;
use primitive_types::U256;
use rand::{RngCore, TryRngCore, rngs::OsRng};
use std::{fs, path::Path, sync::Arc, thread, time::Instant};
use crate::v2::ffi::plain_proof::MatrixMerkleProof;
use crate::v4::api::{
    compute::bf16_max,
    dtype::{bf16_to_f32, f32_biased_exponent, f32_to_bf16, f32_to_fp8_e4m3},
    jackpot_policy::JackpotPolicy,
    layout::lane_assignment,
    noise::{OperandNoise, sample_noise},
    plain_proof::PlainProofV4,
    prequant::{BLOCK_SIZE, exact_norms},
    primitives::{BlockHeader, IncompleteBlockHeader, Sides},
    proof_utils::{check_jackpot_difficulty, nbits_to_difficulty},
    public_params::{CommonParams, Device, HashId, JobParams, OperandParams, Quant},
    quantization::{DOWNSCALE_MIN_SCALED_RMS, DOWNSCALING_OFFSET, Fp8E4M3Quant, NORM_FLOOR},
    transcript::{compute_jackpot_ticket, key_a, key_b},
    utils::{B200, E4M3_EXPONENT_BIAS, downscale_g, xor_fold_extract},
};

pub const M: usize = 1600;
pub const N: usize = 10240;
pub const K: usize = 4096;
const H: usize = 16;
const W: usize = 32;
const HASH: HashId = HashId::Blake3Chunk1024;
pub const TILES: usize = (M / H) * (N / W);
pub const MACS: u64 = (M as u64) * (N as u64) * (K as u64);
type Tree = Arc<MerkleTree>;
#[derive(Default)]
pub struct Resident {
    parent: Option<[u8; 32]>,
    raw_b: Arc<Vec<u8>>,
    trees: Option<(Tree, Tree)>,
    device_seed: Option<[u8; 32]>,
}
#[derive(Clone)]
pub struct DeviceBIdentity{parent:[u8;32],seed:[u8;32],raw:Arc<Vec<u8>>}
impl DeviceBIdentity{
    fn same(&self,other:&Self)->bool{
        self.parent==other.parent&&self.seed==other.seed&&Arc::ptr_eq(&self.raw,&other.raw)
    }
}
impl Resident {
    pub fn take_pipeline_b(&mut self)->Option<DeviceBIdentity>{
        Some(DeviceBIdentity{parent:self.parent?,seed:self.device_seed.take()?,raw:self.raw_b.clone()})
    }
}
pub struct Work {
    header: IncompleteBlockHeader,
    job: JobParams,
    av: Tree,
    av_scale: Tree,
    bv: Tree,
    bv_scale: Tree,
    bits: u32,
    key: [u8; 32],
    ids: Vec<usize>,
}
fn random_plane(rows: usize) -> Result<Vec<u8>> {
    random_plane_while(rows,||true).context("infallible live random A source unexpectedly cancelled")
}
fn random_plane_while(rows: usize, keep:impl Fn()->bool) -> Option<Vec<u8>> {
    // Same triangular int8 support as MODE18's original production-shaped path.
    if !keep(){return None;}
    let mut x = vec![0u8; rows*K];
    let mut rng = rand::rng();
    let mut entropy = [0u8; 16384];
    for dst in x.chunks_mut(entropy.len()/2) {
        if !keep(){return None;}
        rng.fill_bytes(&mut entropy[..dst.len()*2]);
        for (v, s) in dst.iter_mut().zip(entropy.chunks_exact(2)) {
            *v = (i16::from(s[0] & 127) + i16::from(s[1] & 127) - 127) as i8 as u8;
        }
    }
    if keep(){Some(x)}else{None}
}
fn tree(v: &[u8], key: [u8; 32]) -> Result<Tree> {
    Ok(Arc::new(MerkleTree::with_chunk_len(&HASH.pad(v), key, HASH.chunk_len())?))
}
fn scale_tree(rows: usize, key: [u8; 32]) -> Result<Tree> {
    let mut v = vec![0u8; 2*rows*K/BLOCK_SIZE];
    for x in v.chunks_exact_mut(2) { x.copy_from_slice(&0x3f80u16.to_le_bytes()); }
    tree(&v,key)
}
fn opening(t: &MerkleTree, rows: usize, width: usize, start: usize, count: usize) -> Result<MatrixMerkleProof> {
    let row_indices: Vec<_> = (start..(start+count)).collect();
    let leaves = MerkleTree::compute_leaf_indices_from_rows(&row_indices, (rows,width), HASH.chunk_len())?;
    Ok(MatrixMerkleProof{proof:t.get_multileaf_proof(&leaves),row_indices})
}
fn bound(bits:u32) -> [u8;32] {
    let t = nbits_to_difficulty(bits);
    let adj= (H*W*K) as u32;
    let b=if t > U256::MAX/adj {U256::MAX} else { t*adj };
    let mut bytes=[0u8;32]; b.to_little_endian(&mut bytes); bytes
}
fn metadata(v:&[u8],rows:usize)->Result<Vec<[u32;3]>>{
    let ints:Vec<i8>=v.iter().map(|&x|x as i8).collect();
    let ones=vec![0x3f80;rows*K/BLOCK_SIZE];
    let chunks:Result<Vec<_>>=(0..rows.div_ceil(32)).into_par_iter().map(|i|{
        let lo=i*32; let hi=(lo+32).min(rows);
        exact_norms(&ints[lo*K..hi*K],&ones[lo*K/BLOCK_SIZE..hi*K/BLOCK_SIZE],hi-lo,K,BLOCK_SIZE)
    }).collect();
    let floor=f32_to_bf16(NORM_FLOOR)?;
    let quant=Fp8E4M3Quant::new(Device::B200);
    let data:Result<Vec<_>>=chunks?.into_iter().flatten().map(|(l2,linf)|{
        let l2=bf16_max(l2,floor);
        let (a,b)=quant.derive_row_scales(l2,bf16_max(linf,floor),32)?;
        let a=bf16_to_f32(a);
        Ok((a.to_bits(),bf16_to_f32(b).to_bits(),a*bf16_to_f32(l2)))
    }).collect();
    let data=data?;
    let gs=downscale_g(&data.iter().map(|v|v.2).collect::<Vec<_>>(),Device::B200);
    data.into_iter().zip(gs).map(|((a,b,x),g)|{
        ensure!(x.is_finite()&&x>=DOWNSCALE_MIN_SCALED_RMS,"invalid official scaled RMS");
        let exp=f32_biased_exponent(x) as i32-127-DOWNSCALING_OFFSET+E4M3_EXPONENT_BIAS;
        ensure!((0..=15).contains(&exp),"invalid official downscale exponent");
        let th=f32_to_fp8_e4m3(g*x)?;
        Ok([a,b,((exp as u32)<<8)|u32::from(th)])
    }).collect()
}
fn commit_host(
    header:IncompleteBlockHeader,parent:BlockHeader,bits:u32,cache:&mut Resident,
)->Result<(Work,Vec<u8>,Sides<[u8;32]>)>{
    commit_host_a(header,parent,bits,cache,None)
}
fn commit_host_a(
    header:IncompleteBlockHeader,parent:BlockHeader,bits:u32,cache:&mut Resident,raw_a:Option<Vec<u8>>,
)->Result<(Work,Vec<u8>,Sides<[u8;32]>)>{
    ensure!(header.prev_block==parent.block_hash(),"parent changed");
    let job=JobParams{ancestor_header:parent,common:CommonParams{k:K as u32,r:32,quant:Quant::Fp8E4M3Prequant,device:Device::B200},
        operands:Sides{a:OperandParams{num_rows:M as u32,hash_id:HASH,tile_size:H as u32},
                       b:OperandParams{num_rows:N as u32,hash_id:HASH,tile_size:W as u32}},moe:None};
    let a=match raw_a{Some(a)=>a,None=>random_plane(M)?};
    ensure!(a.len()==M*K,"bad raw A size");
    if cache.parent!=Some(parent.block_hash()){
        cache.raw_b=Arc::new(random_plane(N)?);
        let kb=key_b(&parent);
        cache.trees=Some((tree(&cache.raw_b,kb)?,scale_tree(N,kb)?));
        cache.parent=Some(parent.block_hash()); cache.device_seed=None;
    }
    let (bv,bv_scale)=cache.trees.as_ref().context("missing cached B commitments")?.clone();
    let ka=key_a(&header);
    let mut t=Work{header,job,av:tree(&a,ka)?,av_scale:scale_tree(M,ka)?,bv,bv_scale,bits,key:[0;32],ids:Vec::new()};
    let (_,pp)=t.proof(0)?.parse_proof(&header)?;
    let seeds=pp.noise_seeds(&header);
    t.key=pp.jackpot_key(&header);
    Ok((t,a,seeds))
}
pub fn prepare(
    header:IncompleteBlockHeader, parent:BlockHeader, bits:u32, path:&Path, admission:bool, cache:&mut Resident,
    mut quant:impl FnMut(usize,&[u8],&OperandNoise,&[[u32;3]],bool)->Result<Vec<u8>>,
    mut log:impl FnMut(&str),
)->Result<Work>{
    let started=std::time::Instant::now();
    let (mut t,a,seeds)=commit_host(header,parent,bits,cache)?;
    let seed_b=seeds.b;
    let reuse=cache.device_seed==Some(seed_b)&&!admission;
    let merkle_us=started.elapsed().as_micros();
    let mut seed=[0;8]; OsRng.try_fill_bytes(&mut seed).context("OS entropy unavailable")?;
    t.ids=if admission {(0..16).map(|i|i*(TILES-1)/15).collect()} else {vec![0,1+(u64::from_le_bytes(seed)%(TILES as u64-1)) as usize]};
    let ra:Vec<_>=(0..M as u32).collect();
    let rb:Vec<_>=if reuse{vec![]}else{(0..N as u32).collect()};
    let noise=sample_noise(K,32,seeds,&ra,&rb);
    let mut metadata_us=0u128;
    let mut gpu_quant_us=0u128;
    let mut prepare_plane=|rows,raw:&[u8],no:&OperandNoise|->Result<Vec<u8>>{
        let start=std::time::Instant::now(); let row=metadata(raw,rows)?;
        metadata_us+=start.elapsed().as_micros();
        let start=std::time::Instant::now();let q=quant(rows,raw,no,&row,admission)?;
        gpu_quant_us+=start.elapsed().as_micros();
        ensure!(if admission {q.len()==rows*K&&q.iter().all(|x|x&127!=127)} else {q.is_empty()},"GPU resident quantization receipt");
        Ok(q)
    };
    let qa=prepare_plane(M,&a,&noise.a)?;
    let qb=if reuse {Vec::new()} else {prepare_plane(N,&cache.raw_b,&noise.b)?};
    if admission{
        fs::write(path.join("a.bin"),&qa)?;
        fs::write(path.join("b.bin"),&qb)?;
    }else{fs::write(path.join("deferred26.flag"),b"1")?;}
    let mut params=Vec::from(*b"PRLSCN01");
    for v in [M,N,K]{params.extend_from_slice(&(v as u32).to_le_bytes());}
    params.extend_from_slice(&t.key);
    params.extend_from_slice(&bound(bits));
    let mut req=Vec::new();
    for &id in &t.ids {
        req.extend_from_slice(&(id as u32).to_le_bytes());
        if admission {
            let (a,b,dig)=t.sample(id)?;
            let (tr,tc)=(id/(N/W),id%(N/W));
            ensure!(a==qa[tr*H*K..(tr+1)*H*K]&&b==qb[tc*W*K..(tc+1)*W*K],"independent official quantized strip mismatch");
            req.extend_from_slice(&dig);
        }else {req.extend_from_slice(&[0;32]);}
    }
    fs::write(path.join("params.bin"),params)?;
    fs::write(path.join("samples.bin"),req)?;
    cache.device_seed=Some(seed_b);
    log(&format!("[ADA_PREP] merkle_rng_us={merkle_us} meta_us={metadata_us} quant_cuda_wire_us={gpu_quant_us} total_us={} reused_B={}",started.elapsed().as_micros(),u8::from(reuse)));
    Ok(t)
}
// The CPU stage does not update the GPU B seed. The GPU owner may reuse B
// only after the previous F acknowledgement, never from a queued CPU plan.
pub struct PipelinePlan{
    work:Work,a:Vec<u8>,b:Arc<Vec<u8>>,seeds:Sides<[u8;32]>,
    noise_a:OperandNoise,meta_a:Vec<[u32;3]>,
    merkle_us:u128,meta_us:u128,cpu_us:u128,
}
// Intentionally no header/parent/target, transcript key, nonce, lease or files.
pub struct UnboundA { raw:Vec<u8>, meta:Vec<[u32;3]>, pub rng_us:u128, pub meta_us:u128 }
pub fn prepare_unbound_a(keep:impl Fn()->bool)->Result<Option<UnboundA>>{
    let begin=Instant::now();
    let Some(raw)=random_plane_while(M,&keep) else{return Ok(None);};
    let rng_us=begin.elapsed().as_micros();
    if !keep(){return Ok(None);}
    let begin=Instant::now();
    let meta=metadata(&raw,M)?;
    let meta_us=begin.elapsed().as_micros();
    if !keep(){return Ok(None);}
    Ok(Some(UnboundA{raw,meta,rng_us,meta_us}))
}
pub fn pipeline_prepare(
    header:IncompleteBlockHeader,parent:BlockHeader,bits:u32,path:&Path,cache:&mut Resident,ahead:Option<UnboundA>,
)->Result<PipelinePlan>{
    let start=Instant::now();
    let (raw,retained_meta)=match ahead {Some(a)=>(Some(a.raw),Some(a.meta)),None=>(None,None)};
    let (mut work,a,seeds)=commit_host_a(header,parent,bits,cache,raw)?;
    let merkle_us=start.elapsed().as_micros();
    let mut sample_seed=[0;8];OsRng.try_fill_bytes(&mut sample_seed).context("OS entropy unavailable")?;
    work.ids=vec![0,1+(u64::from_le_bytes(sample_seed)%(TILES as u64-1)) as usize];
    let ra:Vec<_>=(0..M as u32).collect();
    let noise_a=sample_noise(K,32,seeds.clone(),&ra,&[]).a;
    let t=Instant::now();
    let meta_a=match retained_meta{Some(m)=>m,None=>metadata(&a,M)?};
    let meta_us=t.elapsed().as_micros();
    fs::write(path.join("deferred26.flag"),b"1")?;
    let mut params=Vec::from(*b"PRLSCN01");
    for v in [M,N,K]{params.extend_from_slice(&(v as u32).to_le_bytes());}
    params.extend_from_slice(&work.key);
    params.extend_from_slice(&bound(bits));
    let mut req=Vec::new();
    for &id in &work.ids{req.extend_from_slice(&(id as u32).to_le_bytes());req.extend_from_slice(&[0;32]);}
    fs::write(path.join("params.bin"),params)?;
    fs::write(path.join("samples.bin"),req)?;
    Ok(PipelinePlan{work,a,b:cache.raw_b.clone(),seeds,noise_a,meta_a,merkle_us,meta_us,cpu_us:start.elapsed().as_micros()})
}
impl PipelinePlan{
    pub fn quantize(
        self,resident_b:Option<&DeviceBIdentity>,
        mut quant:impl FnMut(usize,&[u8],&OperandNoise,&[[u32;3]])->Result<Vec<u8>>,
        mut log:impl FnMut(&str),
    )->Result<(Work,DeviceBIdentity)>{
        let started=Instant::now();
        let identity=DeviceBIdentity{parent:self.work.header.prev_block,seed:self.seeds.b,raw:self.b.clone()};
        let reuse=resident_b.is_some_and(|resident|resident.same(&identity));
        let t=Instant::now();
        ensure!(quant(M,&self.a,&self.noise_a,&self.meta_a)?.is_empty(),"GPU resident quantization receipt");
        let mut quant_us=t.elapsed().as_micros();
        let mut meta_us=self.meta_us;
        if !reuse{
            let rb:Vec<_>=(0..N as u32).collect();
            let noise_b=sample_noise(K,32,self.seeds,&[],&rb).b;
            let t=Instant::now();
            let meta_b=metadata(&self.b,N)?;
            meta_us+=t.elapsed().as_micros();
            let t=Instant::now();
            ensure!(quant(N,&self.b,&noise_b,&meta_b)?.is_empty(),"GPU resident quantization receipt");
            quant_us+=t.elapsed().as_micros();
        }
        log(&format!("[ADA_PREP] merkle_rng_us={} meta_us={meta_us} quant_cuda_wire_us={quant_us} total_us={} reused_B={}",self.merkle_us,self.cpu_us+started.elapsed().as_micros(),u8::from(reuse)));
        Ok((self.work,identity))
    }
}
impl Work{
    fn proof(&self,id:usize)->Result<PlainProofV4>{
        ensure!(id<TILES,"tile out of range");
        let (r,c)=(id/(N/W)*H,id%(N/W)*W);
        Ok(PlainProofV4{job:self.job.clone(),ancestor_chain:vec![],
            values:Sides{a:opening(&self.av,M,K,r,H)?,b:opening(&self.bv,N,K,c,W)?},
            scales:Sides{a:opening(&self.av_scale,M,2*K/BLOCK_SIZE,r,H)?,b:opening(&self.bv_scale,N,2*K/BLOCK_SIZE,c,W)?},
            moe_witness:None})
    }
    fn sample(&self,id:usize)->Result<(Vec<u8>,Vec<u8>,[u8;32])>{
        let (pp,a,b)=prepare_policy_inputs(&self.header,&self.proof(id)?)?;
        ensure!(pp.jackpot_key(&self.header)==self.key,"independent jackpot key mismatch");
        let v=B200{}.matmul_fp8(&a.built.noised_part,&b.built.noised_part,None,H,W,K)?;
        let msg=xor_fold_extract(&v,&lane_assignment(H,W));
        let dig=compute_jackpot_ticket(&pp.noise_seeds(&self.header).a,&msg).jackpot;
        Ok((a.built.noised_part,b.built.noised_part,dig))
    }
    pub fn check_resident(&self,path:&Path)->Result<()>{
        let g=fs::read(path.join("gpu-samples.bin"))?;
        let strips=fs::read(path.join("gpu-strips.bin"))?;
        ensure!(g.len()==self.ids.len()*36&&strips.len()==self.ids.len()*(H+W)*K,"GPU strips/record length mismatch");
        for ((&id,d),s) in self.ids.iter().zip(g.chunks_exact(36)).zip(strips.chunks_exact((H+W)*K)){
            ensure!(d[..4]==(id as u32).to_le_bytes(),"GPU sample id changed");
            let (a,b,want)=self.sample(id)?;
            ensure!(a==s[..H*K]&&b==s[H*K..]&&want==d[4..],"official resident GPU strip/ticket mismatch");
        }
        Ok(())
    }
    // Same two official samples, immutable work, and same input bytes.
    // Both scoped verifiers are joined even if one reports an error or panics.
    pub fn check_pipeline_pair(&self,path:&Path)->Result<[u128;2]>{
        const STRIP:usize=(H+W)*K;
        ensure!(self.ids.len()==2,"pipeline must retain both official samples");
        let sample_path=path.join("gpu-samples.bin");
        let strip_path=path.join("gpu-strips.bin");
        ensure!(fs::metadata(&sample_path)?.len()==72&&fs::metadata(&strip_path)?.len()==(2*STRIP) as u64,
            "GPU strips/record length mismatch");
        let g=fs::read(sample_path)?;
        let strips=fs::read(strip_path)?;
        ensure!(g.len()==72&&strips.len()==2*STRIP,"GPU strips/record length changed");
        let check=|i:usize|->Result<u128>{
            let t=Instant::now();
            let id=self.ids[i];
            let d=&g[i*36..(i+1)*36];
            let strip=&strips[i*STRIP..(i+1)*STRIP];
            ensure!(d[..4]==(id as u32).to_le_bytes(),"GPU sample id changed");
            let (a,b,want)=self.sample(id)?;
            ensure!(a==strip[..H*K]&&b==strip[H*K..]&&want==d[4..],"official resident GPU strip/ticket mismatch");
            Ok(t.elapsed().as_micros())
        };
        official_pair(||check(0),||check(1))
    }
    pub fn proof_bytes(&self,id:usize,got:&[u8])->Result<Option<Vec<u8>>>{
        let p=self.proof(id)?;
        let (pp,a,b)=prepare_policy_inputs(&self.header,&p)?;
        let Some(msg)=JackpotPolicy::for_device(Device::B200).evaluate(&a,&b,K,H,W)? else{return Ok(None);};
        let ticket=compute_jackpot_ticket(&pp.noise_seeds(&self.header).a,&msg);
        ensure!(ticket.jackpot.as_slice()==got,"GPU hit differs from independent official ticket");
        check_jackpot_difficulty(&ticket.jackpot,self.bits,H as u32,W as u32,K as u32)?;
        let serialized=p.to_bytes()?;
        verify_plain_proof(&self.header,&PlainProofV4::from_bytes(&serialized)?,Some(self.bits))?;
        Ok(Some(serialized))
    }
}


// Used by the production verifier, including error precedence and both joins.
fn official_pair<A:Send,B:Send>(
    a:impl FnOnce()->Result<A>+Send,b:impl FnOnce()->Result<B>+Send,
)->Result<[u128;2]> where A:Into<u128>,B:Into<u128>{
    thread::scope(|scope|{
        let v0=scope.spawn(a);
        let v1=scope.spawn(b);
        let r0=v0.join();
        let r1=v1.join();
        Ok([r0.map_err(|_|anyhow::anyhow!("official sample 0 panicked"))??.into(),
            r1.map_err(|_|anyhow::anyhow!("official sample 1 panicked"))??.into()])
    })
}

#[cfg(test)]
mod pipeline_verifier_tests{
    #[test] fn unbound_random_a_honours_cancellation_before_or_during_generation(){
        use std::cell::Cell;
        assert!(super::prepare_unbound_a(||false).unwrap().is_none());
        let calls=Cell::new(0);
        assert!(super::prepare_unbound_a(||{calls.set(calls.get()+1);calls.get()<3}).unwrap().is_none());
        assert_eq!(calls.get(),3);
    }

    use super::*;
    use std::sync::{Barrier,atomic::{AtomicUsize,Ordering}};
    #[test] fn both_official_checks_run_concurrently_before_success(){
        let gate=Barrier::new(2);
        let calls=AtomicUsize::new(0);
        let out=official_pair(||{gate.wait();calls.fetch_add(1,Ordering::SeqCst);Ok(11u128)},
                              ||{gate.wait();calls.fetch_add(1,Ordering::SeqCst);Ok(21u128)}).unwrap();
        assert_eq!(out,[11,21]);assert_eq!(calls.load(Ordering::SeqCst),2);
    }
    #[test] fn independently_drawn_factors_match_the_original_combined_request(){
        let seeds=Sides{a:[5;32],b:[6;32]};
        let both=sample_noise(64,32,seeds,&[0,33],&[19,65]);
        let a=sample_noise(64,32,seeds,&[0,33],&[]).a;
        let b=sample_noise(64,32,seeds,&[],&[19,65]).b;
        assert_eq!((a.e,a.f),(both.a.e,both.a.f));
        assert_eq!((b.e,b.f),(both.b.e,both.b.f));
    }
    #[test] fn gpu_b_reuse_binds_parent_seed_and_live_allocation(){
        let key=DeviceBIdentity{parent:[0;32],seed:[1;32],raw:Arc::new(vec![2;8])};
        assert!(key.same(&key.clone()));
        assert!(!key.same(&DeviceBIdentity{parent:[3;32],..key.clone()}));
        assert!(!key.same(&DeviceBIdentity{seed:[4;32],..key.clone()}));
        assert!(!key.same(&DeviceBIdentity{raw:Arc::new(vec![2;8]),..key.clone()}));
    }
    #[test] fn one_failed_sample_cannot_publish_and_other_is_joined(){
        let calls=AtomicUsize::new(0);
        let out=official_pair(||{calls.fetch_add(1,Ordering::SeqCst);Ok(11u128)},
                              ||{calls.fetch_add(1,Ordering::SeqCst);Err::<u128,_>(anyhow::anyhow!("sample mismatch"))});
        assert!(out.is_err());assert_eq!(calls.load(Ordering::SeqCst),2);
    }
}
