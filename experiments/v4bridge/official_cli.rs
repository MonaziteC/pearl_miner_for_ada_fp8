// Benchmark adapter; linked to the pinned official zk-pow crate.
use anyhow::{Result,ensure,Context};
use std::{fs,io::{Write,BufWriter},path::Path, time::Instant};
use zk_pow::v4::api::{
    mine::ada_candidate,
    plain_proof::PlainProofV4,
    primitives::{BlockHeader,IncompleteBlockHeader},
    public_params::Device,
    verify::{ada_bridge_record,verify_plain_proof},
};
const RECORD:usize=33954;
const DIGEST:usize=33888;
const BOUND:usize=33920;
const POLICY:usize=33952;
const ACCEPTED:usize=33953;
fn header_path(dir:&Path,i:usize)->std::path::PathBuf{dir.join("proofs").join(format!("{i:06}.header"))}
fn proof_path(dir:&Path,i:usize)->std::path::PathBuf{dir.join("proofs").join(format!("{i:06}.proof"))}
fn wins(d:&[u8],bound:&[u8])->bool{
    for i in (0..32).rev(){if d[i]!=bound[i]{return d[i]<bound[i];}} true
}
fn generate(dir:&Path,count:usize)->Result<()>{
    ensure!((1..=4096).contains(&count),"count must be 1..4096");
    fs::create_dir_all(dir.join("proofs"))?;
    let mut out=BufWriter::new(fs::File::create(dir.join("jobs.bin"))?);
    out.write_all(b"PRLV4B01")?;out.write_all(&(count as u32).to_le_bytes())?;
    let start=Instant::now();let mut admissible=0usize;let mut hits=0usize;let mut accepted=0usize;
    let parent=BlockHeader::default();
    for i in 0..count{
        let mut root=[0u8;32];root[..8].copy_from_slice(&(i as u64).to_le_bytes());
        let header=IncompleteBlockHeader{prev_block:parent.block_hash(),merkle_root:root,nbits:0x1e0fffff,..Default::default()};
        // Exactly ONE candidate, no retry for success, no selection of inputs.
        let proof=ada_candidate(&header,&parent,Device::B200)?;
        let rec=ada_bridge_record(&header,&proof)?;
        admissible+=rec[POLICY] as usize;accepted+=rec[ACCEPTED] as usize;
        hits+=wins(&rec[DIGEST..DIGEST+32],&rec[BOUND..BOUND+32]) as usize;
        fs::write(header_path(dir,i),header.to_bytes())?;
        fs::write(proof_path(dir,i),proof.to_bytes()?)?;
        out.write_all(&rec)?;
        if (i+1)%32==0{println!("[OFFICIAL_GENERATE] {}/{}",i+1,count);}
    }
    out.flush()?;
    println!("[OFFICIAL_GENERATE] count={count} policy_admissible={admissible} target_hits={hits} verifier_accepted={accepted} elapsed_s={:.3}",start.elapsed().as_secs_f64());
    ensure!(accepted>0,"no accepted official candidates; inspect distribution/policy");
    Ok(())
}
fn verify(dir:&Path,gpu:&Path)->Result<()>{
    let data=fs::read(dir.join("jobs.bin"))?;
    ensure!(data.len()>=12 && &data[..8]==b"PRLV4B01","bad input");
    let count=u32::from_le_bytes(data[8..12].try_into()?) as usize;
    ensure!(data.len()==12+count*RECORD,"bad input length");
    let g=fs::read(gpu).with_context(||format!("read {}",gpu.display()))?;
    ensure!(g.len()==count*33,"GPU result length mismatch");
    let mut hits=0usize;let mut accepted=0usize;let mut rejected_policy=0usize;
    let start=Instant::now();
    for i in 0..count {
        let rec=&data[12+i*RECORD..12+(i+1)*RECORD];let d=&g[33*i+1..33*i+33];
        ensure!(d==&rec[DIGEST..DIGEST+32],"GPU digest differs at job {i}");
        let hit=wins(d,&rec[BOUND..BOUND+32]);
        ensure!(g[33*i]==hit as u8,"GPU difficulty differs at job {i}");
        if !hit{continue;}
        hits+=1;
        let header=IncompleteBlockHeader::from_bytes(&fs::read(header_path(dir,i))?)?;
        let proof=PlainProofV4::from_bytes(&fs::read(proof_path(dir,i))?)?;
        let fresh=ada_bridge_record(&header,&proof)?;
        ensure!(fresh==rec,"official re-open mismatch at job {i}");
        let result=verify_plain_proof(&header,&proof,None);
        let ok=result.is_ok();
        if ok{accepted+=1;}else{rejected_policy+=1;println!("[OFFICIAL_REJECT] job={i} reason={:#}",result.unwrap_err());}
        ensure!(ok==(rec[ACCEPTED]!=0),"acceptance mismatch at job {i}");
    }
    ensure!(accepted>0,"no GPU hits accepted");
    println!("[OFFICIAL_GPU_VERIFY] jobs={count} hits={hits} accepted={accepted} rejected={rejected_policy} elapsed_s={:.3} PASS",start.elapsed().as_secs_f64());
    Ok(())
}

mod production {
    use super::*;
    use pearl_blake3::MerkleTree;
    use rand::RngCore;
    use zk_pow::v2::ffi::plain_proof::MatrixMerkleProof;
    use zk_pow::v4::api::{
        prequant::BLOCK_SIZE,primitives::Sides,
        public_params::{CommonParams,HashId,JobParams,OperandParams,Quant},
        verify::{ada_scan_keys,ada_scan_inputs,ada_scan_digest,ada_scan_share_bound,ada_scan_full_inputs,ada_scan_cached25,ada_scan_noise_cpu25,AdaPrepCache25,ada_cached26,ada_cached27,ada_quant_cpu26,ada_sample26,ada_verify26},
    };
    pub const M:usize=1600;pub const N:usize=10240;pub const K:usize=4096;
    const H:usize=16;const W:usize=32;
    const HASH:HashId=HashId::Blake3Chunk1024;
    pub const TILES:usize=M/H*(N/W);
    pub(super) struct Trees { av:MerkleTree,as_:MerkleTree,bv:std::sync::Arc<MerkleTree>,bs:std::sync::Arc<MerkleTree>,header:IncompleteBlockHeader,job:JobParams }
    fn trees(a:&[u8],b:&[u8],header:IncompleteBlockHeader,parent:BlockHeader)->Result<Trees>{
        ensure!(a.len()==M*K&&b.len()==N*K,"raw plane length");
        ensure!(header.prev_block==parent.block_hash(),"unexpected parent");
        let scale=|rows:usize| (0..rows*K/BLOCK_SIZE).flat_map(|_|0x3f80u16.to_le_bytes()).collect::<Vec<u8>>();
        let (ka,kb)=ada_scan_keys(&header,&parent);
        let tree=|x:&[u8],key| MerkleTree::with_chunk_len(&HASH.pad(x),key,HASH.chunk_len());
        let job=JobParams{ancestor_header:parent,common:CommonParams{k:K as u32,r:32,quant:Quant::Fp8E4M3Prequant,device:Device::B200},
            operands:Sides{a:OperandParams{num_rows:M as u32,hash_id:HASH,tile_size:H as u32},b:OperandParams{num_rows:N as u32,hash_id:HASH,tile_size:W as u32}},moe:None};
        Ok(Trees{av:tree(a,ka)?,as_:tree(&scale(M),ka)?,bv:std::sync::Arc::new(tree(b,kb)?),bs:std::sync::Arc::new(tree(&scale(N),kb)?),header,job})
    }
    fn opening(t:&MerkleTree,rows:usize,rowbytes:usize,base:usize,count:usize)->Result<MatrixMerkleProof>{
        let ri:Vec<usize>=(base..base+count).collect();
        let leaves=MerkleTree::compute_leaf_indices_from_rows(&ri,(rows,rowbytes),HASH.chunk_len())?;
        Ok(MatrixMerkleProof{proof:t.get_multileaf_proof(&leaves),row_indices:ri})
    }
    fn proof(t:&Trees,tr:usize,tc:usize)->Result<PlainProofV4>{
        ensure!(tr<M/H&&tc<N/W,"tile out of range");
        Ok(PlainProofV4{job:t.job.clone(),ancestor_chain:vec![],
          values:Sides{a:opening(&t.av,M,K,tr*H,H)?,b:opening(&t.bv,N,K,tc*W,W)?},
          scales:Sides{a:opening(&t.as_,M,2*K/BLOCK_SIZE,tr*H,H)?,b:opening(&t.bs,N,2*K/BLOCK_SIZE,tc*W,W)?},moe_witness:None})
    }
    pub fn generate_scan(dir:&Path)->Result<()>{
        let parent=BlockHeader::default();let header=IncompleteBlockHeader{prev_block:parent.block_hash(),nbits:0x1d0fffff,..Default::default()};
        generate_live(dir,header,parent,header.nbits)
    }
    pub fn generate_live(dir:&Path,header:IncompleteBlockHeader,parent:BlockHeader,share_bits:u32)->Result<()>{
        fs::create_dir_all(dir)?;
        let mut rng=rand::rng();
        let mut random=|n:usize|{let mut x=vec![0;n];for v in &mut x{let q=rng.next_u32();*v=((q&127)as i16+((q>>16)&127)as i16-127)as i8 as u8;}x};
        let a=random(M*K);let b=random(N*K);
        let now=Instant::now();let t=trees(&a,&b,header,parent)?;
        fs::write(dir.join("header.bin"),header.to_bytes())?;
        fs::write(dir.join("parent.bin"),parent.to_bytes())?;
        fs::write(dir.join("sharebits.bin"),share_bits.to_le_bytes())?;
        fs::write(dir.join("raw-a.bin"),&a)?;fs::write(dir.join("raw-b.bin"),&b)?;
        let (first_a,first_b,key,bound)=ada_scan_inputs(&header,&proof(&t,0,0)?)?;
        let qnow=Instant::now();
        let (qa,qb)=ada_scan_full_inputs(&header,&proof(&t,0,0)?,&a,&b)?;
        ensure!(qa[..H*K]==first_a&&qb[..W*K]==first_b,"bulk quantization first tile mismatch");
        println!("[POOL_PREP24] full_operand_quant_s={:.6} shared_noise_bases=1",qnow.elapsed().as_secs_f64());
        ensure!(qa.len()==M*K&&qb.len()==N*K,"quantized length");
        fs::write(dir.join("a.bin"),&qa)?;fs::write(dir.join("b.bin"),&qb)?;
        let mut params=Vec::new();params.extend_from_slice(b"PRLSCN01");
        for v in [M,N,K]{params.extend_from_slice(&(v as u32).to_le_bytes());}
        params.extend_from_slice(&key);params.extend_from_slice(&ada_scan_share_bound(share_bits,H as u32,W as u32,K as u32));fs::write(dir.join("params.bin"),params)?;
        let mut samples=Vec::new();
        for i in 0..16 {
            let id=i*(TILES-1)/15;let tr=id/(N/W);let tc=id%(N/W);
            let p=proof(&t,tr,tc)?;
            let (x,y,kk,bb)=ada_scan_inputs(&header,&p)?;
            ensure!(x==qa[tr*H*K..(tr+1)*H*K]&&y==qb[tc*W*K..(tc+1)*W*K]&&kk==key&&bb==bound,"cross tile inconsistent");
            samples.extend_from_slice(&(id as u32).to_le_bytes());
            samples.extend_from_slice(&ada_scan_digest(&header,&p)?);
        }
        fs::write(dir.join("samples.bin"),samples)?;
        println!("[SCAN_OFFICIAL_GENERATE] M={M} N={N} K={K} tiles={TILES} sample_digests=16 shared_commitment=1 elapsed_s={:.3} PASS",now.elapsed().as_secs_f64());
        Ok(())
    }
    pub fn check(dir:&Path,file:&Path)->Result<()>{
        let (a,r)=check_live(dir,file)?;ensure!(a>0,"no officially accepted GPU hits");println!("[SCAN_OFFICIAL_VERIFY] hits={} accepted={a} rejected={r} PASS",a+r);Ok(())
    }
    pub fn check_live(dir:&Path,file:&Path)->Result<(usize,usize)>{
        let h=IncompleteBlockHeader::from_bytes(&fs::read(dir.join("header.bin"))?)?;
        let parent=BlockHeader::from_bytes(&fs::read(dir.join("parent.bin"))?)?;
        let bits=u32::from_le_bytes(fs::read(dir.join("sharebits.bin"))?.try_into().map_err(|_|anyhow::anyhow!("bad share bits"))?);
        let t=trees(&fs::read(dir.join("raw-a.bin"))?,&fs::read(dir.join("raw-b.bin"))?,h,parent)?;
        let data=fs::read(file)?;
        ensure!(data.len()%36==0,"invalid hits record");
        let mut seen=std::collections::HashSet::new();let mut accepted=0usize;let mut rejected=0usize;
        for r in data.chunks_exact(36){
            let id=u32::from_le_bytes(r[..4].try_into()?) as usize;
            ensure!(id<TILES&&seen.insert(id),"invalid/duplicate tile {id}");
            let p=proof(&t,id/(N/W),id%(N/W))?;
            ensure!(ada_scan_digest(&h,&p)?==r[4..36],"GPU digest mismatch at tile {id}");
            match verify_plain_proof(&h,&p,Some(bits)){Ok(())=>accepted+=1,Err(e)=>{rejected+=1;println!("[SCAN_POLICY_REJECT] tile={id} reason={e:#}");}}
        }
        println!("[POOL_VERIFY] hits={} accepted={accepted} rejected={rejected} share_bits={bits:08x}",seen.len());
        Ok((accepted,rejected))
    }
    #[derive(Default)]
    pub(super) struct Prep25{
        parent:Option<[u8;32]>,b:Vec<u8>,bt:Option<(std::sync::Arc<MerkleTree>,std::sync::Arc<MerkleTree>)>,cache:AdaPrepCache25,
    }
    pub(super) fn live25<F>(dir:&Path,header:IncompleteBlockHeader,parent:BlockHeader,bits:u32,cal:bool,defer:bool,state:&mut Prep25,noise:F)->Result<Trees>
    where F:FnMut(&[u8],&[u8],&[u8],&[[u32;3]],usize,usize)->Result<Vec<u8>>{
        fs::create_dir_all(dir)?;
        let start=Instant::now();let mut rng=rand::rng();
        let mut random=|n:usize|{let mut x=vec![0;n];for v in &mut x{let q=rng.next_u32();*v=((q&127)as i16+((q>>16)&127)as i16-127)as i8 as u8;}x};
        let a=random(M*K);
        if state.parent!=Some(parent.block_hash()){
            state.b=random(N*K);state.bt=None;state.cache=AdaPrepCache25::default();state.parent=Some(parent.block_hash());
        }
        let (ka,kb)=ada_scan_keys(&header,&parent);
        let scale=|rows:usize| (0..rows*K/BLOCK_SIZE).flat_map(|_|0x3f80u16.to_le_bytes()).collect::<Vec<u8>>();
        let tree=|x:&[u8],key| MerkleTree::with_chunk_len(&HASH.pad(x),key,HASH.chunk_len());
        if state.bt.is_none(){state.bt=Some((std::sync::Arc::new(tree(&state.b,kb)?),std::sync::Arc::new(tree(&scale(N),kb)?)));}
        let (bv,bs)=state.bt.as_ref().unwrap();
        let job=JobParams{ancestor_header:parent,common:CommonParams{k:K as u32,r:32,quant:Quant::Fp8E4M3Prequant,device:Device::B200},
            operands:Sides{a:OperandParams{num_rows:M as u32,hash_id:HASH,tile_size:H as u32},b:OperandParams{num_rows:N as u32,hash_id:HASH,tile_size:W as u32}},moe:None};
        let t=Trees{av:tree(&a,ka)?,as_:tree(&scale(M),ka)?,bv:bv.clone(),bs:bs.clone(),header,job};
        let merkle_s=start.elapsed().as_secs_f64();
        let now=Instant::now();
        let (qa,qb,key,reuse)=if defer{
            ada_cached27(&header,&proof(&t,0,0)?,&a,&state.b,&mut state.cache,cal,noise)?
        }else{
            ada_cached26(&header,&proof(&t,0,0)?,&a,&state.b,&mut state.cache,noise)?
        };
        let quant_s=now.elapsed().as_secs_f64();
        ensure!(if defer&&!cal{qa.is_empty()&&qb.is_empty()}else{qa.len()==M*K&&qb.len()==N*K},"prep27 quant shape");
        let mut params=Vec::new();params.extend_from_slice(b"PRLSCN01");
        for v in [M,N,K]{params.extend_from_slice(&(v as u32).to_le_bytes());}
        params.extend_from_slice(&key);params.extend_from_slice(&ada_scan_share_bound(bits,H as u32,W as u32,K as u32));
        let now=Instant::now();let mut samples=Vec::new();let n=if cal{16}else{2};
        // One sample at tile zero and one independently randomized tile in
        // measured rounds; calibration checks 16. Every share is still verified.
        for i in 0..n{
            let id=if cal{i*(TILES-1)/15}else if i==0{0}else{1+rng.next_u32()as usize%(TILES-1)};
            let tr=id/(N/W);let tc=id%(N/W);
            samples.extend_from_slice(&(id as u32).to_le_bytes());
            if defer&&!cal{samples.extend_from_slice(&[0u8;32]);}
            else{
                let p=proof(&t,tr,tc)?;let (x,y,kk,digest)=ada_sample26(&header,&p)?;
                ensure!(x==qa[tr*H*K..(tr+1)*H*K]&&y==qb[tc*W*K..(tc+1)*W*K]&&kk==key,"prep26 official strip mismatch");
                samples.extend_from_slice(&digest);
            }
        }
        let sample_s=now.elapsed().as_secs_f64();let now=Instant::now();
        if !defer||cal{fs::write(dir.join("a.bin"),qa)?;fs::write(dir.join("b.bin"),qb)?;}
        fs::write(dir.join("params.bin"),params)?;fs::write(dir.join("samples.bin"),samples)?;
        if defer&&!cal{fs::write(dir.join("deferred26.flag"),b"1")?;}
        fs::write(dir.join("header.bin"),header.to_bytes())?;fs::write(dir.join("parent.bin"),parent.to_bytes())?;
        println!("[PREP25_JOB] reuse_B={reuse} merkle_s={merkle_s:.6} quant_s={quant_s:.6} sample_s={sample_s:.6} io_s={:.6} total_s={:.6} samples={n}",now.elapsed().as_secs_f64(),start.elapsed().as_secs_f64());
        Ok(t)
    }

    pub fn cache_test25(dir:&Path)->Result<()>{
        let parent=BlockHeader::default();
        let header=IncompleteBlockHeader{prev_block:parent.block_hash(),nbits:0x1d0fffff,..Default::default()};
        let mut state=Prep25::default();
        let j0=dir.join("job0");let j1=dir.join("job1");
        let mut calls=0;
        let mut exact=|e:&[u8],f:&[u8],v:&[u8],rows:&[[u32;3]],m:usize,n:usize|{
            calls+=1;ada_quant_cpu26(e,f,v,rows,m,n)
        };
        let t0=live25(&j0,header,parent,header.nbits,false,false,&mut state,&mut exact)?;
        let t1=live25(&j1,header,parent,header.nbits,false,false,&mut state,&mut exact)?;
        ensure!(calls==3,"B noise recomputed: calls={calls}");
        ensure!(fs::read(j0.join("a.bin"))?!=fs::read(j1.join("a.bin"))?,"duplicate A");
        ensure!(fs::read(j0.join("b.bin"))?==fs::read(j1.join("b.bin"))?,"cached B changed");
        let p0=fs::read(j0.join("params.bin"))?;let p1=fs::read(j1.join("params.bin"))?;
        ensure!(p0[20..52]!=p1[20..52],"duplicate jackpot key");
        ensure!(std::sync::Arc::ptr_eq(&t0.bv,&t1.bv),"B tree not reused");
        ensure!(std::sync::Arc::ptr_eq(&t0.bs,&t1.bs),"B scale tree not reused");
        ensure!(ada_scan_digest(&header,&proof(&t0,0,0)?)?!=ada_scan_digest(&header,&proof(&t1,0,0)?)?,"duplicate digest");
        for t in [&t0,&t1]{
            for id in [0usize,TILES-1]{
                let p=proof(t,id/(N/W),id%(N/W))?;let dg=ada_scan_digest(&header,&p)?;
                ensure!(ada_verify26(&header,&p,header.nbits,&dg)?==verify_plain_proof(&header,&p,Some(header.nbits)).is_ok(),"single-pass policy differs from official");
            }
        }
        println!("[VERIFY26_GATE] official_equivalence=4 PASS");
        println!("[CACHE25_GATE] fresh_A=2 distinct_keys=2 B_noise_calls=1 B_tree_shared=1 official_sample_checks=4 PASS");
        Ok(())
    }
    pub fn resident_test27(dir:&Path)->Result<()>{
        let parent=BlockHeader::default();
        let header=IncompleteBlockHeader{prev_block:parent.block_hash(),nbits:0x1d0fffff,..Default::default()};
        let mut state=Prep25::default();let mut a=Vec::new();let mut b=Vec::new();let mut calls=0;
        let mut prev=None;
        for seq in 0..2{
            let path=dir.join(format!("job{seq}"));
            let t=live25(&path,header,parent,header.nbits,false,true,&mut state,|e,f,v,row,m,n|{
                let out=ada_quant_cpu26(e,f,v,row,m,n)?;calls+=1;
                if m==M{a=out;}else{b=out;}Ok(Vec::new())
            })?;
            ensure!(!path.join("a.bin").exists()&&!path.join("b.bin").exists(),"full matrix file leaked");
            let params=fs::read(path.join("params.bin"))?;let key=params[20..52].to_vec();
            ensure!(prev.as_ref()!=Some(&key),"repeated resident key");prev=Some(key);
            let req=fs::read(path.join("samples.bin"))?;let mut dg=Vec::new();let mut strips=Vec::new();
            for rec in req.chunks_exact(36){
                let id=u32::from_le_bytes(rec[..4].try_into()?)as usize;let tr=id/(N/W);let tc=id%(N/W);
                dg.extend_from_slice(&rec[..4]);dg.extend_from_slice(&ada_scan_digest(&header,&proof(&t,tr,tc)?)?);
                strips.extend_from_slice(&a[tr*H*K..(tr+1)*H*K]);strips.extend_from_slice(&b[tc*W*K..(tc+1)*W*K]);
            }
            fs::write(path.join("gpu-0.bin"),[])?;fs::write(path.join("gpu-samples.bin"),dg)?;fs::write(path.join("gpu-strips.bin"),&strips)?;
            ensure!(verify25(&t,&path,0,header.nbits)?==(0,0),"resident verify gate");
            strips[0]^=1;fs::write(path.join("gpu-strips.bin"),strips)?;
            ensure!(verify25(&t,&path,0,header.nbits).is_err(),"corrupted resident strip accepted");
        }
        ensure!(calls==3,"resident cache failed");
        println!("[RESIDENT27_GATE] fresh_A=2 B_quant=1 no_full_files=1 correct_samples=4 corruption_rejected=2 PASS");Ok(())
    }
    pub(super) fn verify25(t:&Trees,path:&Path,id:i32,bits:u32)->Result<(usize,usize)>{
        use plonky2_maybe_rayon::*;
        let data=fs::read(path.join(format!("gpu-{id}.bin")))?;ensure!(data.len()%36==0,"invalid hit record");
        let mut seen=std::collections::HashSet::new();
        for r in data.chunks_exact(36){let id=u32::from_le_bytes(r[..4].try_into()?)as usize;ensure!(id<TILES&&seen.insert(id),"invalid or duplicate hit");}
        let records:Vec<&[u8]>=data.chunks_exact(36).collect();
        let result:Result<Vec<bool>>=records.par_iter().map(|r|{
            let id=u32::from_le_bytes(r[..4].try_into()?)as usize;
            ada_verify26(&t.header,&proof(t,id/(N/W),id%(N/W))?,bits,&r[4..36])
        }).collect();
        let result=result?;let a=result.iter().filter(|&&v|v).count();let b=result.len()-a;
        if path.join("deferred26.flag").exists(){
            let requested=fs::read(path.join("samples.bin"))?;let returned=fs::read(path.join("gpu-samples.bin"))?;
            ensure!(requested.len()==72&&returned.len()==72,"missing deferred samples");
            let strips=fs::read(path.join("gpu-strips.bin"))?;let params=fs::read(path.join("params.bin"))?;
            ensure!(strips.len()==2*(H+W)*K,"resident sample strip length");
            let pairs:Vec<(&[u8],&[u8])>=requested.chunks_exact(36).zip(returned.chunks_exact(36)).collect();
            pairs.par_iter().enumerate().try_for_each(|(i,(q,g))|->Result<()>{
                ensure!(q[..4]==g[..4],"deferred sample id mismatch");
                let id=u32::from_le_bytes(q[..4].try_into()?)as usize;ensure!(id<TILES,"sample out of range");
                let tr=id/(N/W);let tc=id%(N/W);
                let (x,y,key,d)=ada_sample26(&t.header,&proof(t,tr,tc)?)?;
                let base=i*(H+W)*K;
                ensure!(x==strips[base..base+H*K]&&y==strips[base+H*K..base+(H+W)*K]&&key==params[20..52]&&d==g[4..36],"deferred official resident sample mismatch");Ok(())
            })?;
            println!("[DEFERRED26_GATE] worker={id} samples=2 PASS");
        }
        println!("[VERIFY26] worker={id} shares={} accepted={a} rejected={b} single_policy_replay=1 parallel=1",result.len());Ok((a,b))
    }

}


mod local23 {
    use super::*;
    use std::{io::{BufRead,BufReader},net::{TcpListener,TcpStream},path::PathBuf,process::Command,time::Duration};
    use serde_json::{Value,json};
    use sha2::{Sha256,Digest};
    const SHARE_BITS:u32=0x1c3fffff;
    const ROUNDS:usize=48;
    const BATCH28:usize=8;
    const VERIFY_THREADS28:usize=3;
    #[derive(Clone)] struct Node { ctl:PathBuf,user:String,pass:String }
    impl Node {
        fn open(path:&Path)->Result<Self>{
            let cfg=fs::read_to_string(path)?;
            let get=|k:&str|->Option<String>{cfg.lines().filter_map(|l|l.trim().split_once('=')).find(|(a,_)|a.trim()==k).map(|(_,b)|b.trim().to_string())};
            ensure!(get("regtest").as_deref()==Some("1")&&get("notls").as_deref()==Some("1"),"require Regtest starter config (regtest=1,notls=1)");
            ensure!(get("rpclisten").as_deref()==Some("127.0.0.1:18334"),"require loopback Regtest RPC 18334");
            let ctl=path.parent().context("config parent")?.join("prlctl.exe");
            ensure!(ctl.is_file(),"prlctl.exe must be next to Regtest config");
            Ok(Self{ctl,user:get("rpcuser").context("rpcuser missing")?,pass:get("rpcpass").context("rpcpass missing")?})
        }
        fn rpc(&self,method:&str,args:&[&str])->Result<Value>{
            let out=Command::new(&self.ctl).args(["--regtest","--notls","-s","127.0.0.1:18334","-u",&self.user,"-P",&self.pass,method]).args(args).output()?;
            ensure!(out.status.success(),"Regtest RPC {method} failed (check node is running and selected config)");
            let s=String::from_utf8(out.stdout)?;
            if method=="getbestblockhash"{
                return Ok(Value::String(s.trim().trim_matches('"').to_string()));
            }
            serde_json::from_str(&s).with_context(||format!("invalid node RPC {method} response"))
        }
    }
    fn unhex(s:&str)->Result<Vec<u8>>{
        ensure!(s.len()%2==0&&s.is_ascii(),"bad hex");
        (0..s.len()).step_by(2).map(|i|u8::from_str_radix(&s[i..i+2],16).map_err(Into::into)).collect()
    }
    fn hash(s:&str,field:&str)->Result<[u8;32]>{
        ensure!(s.len()==64,"invalid {field}: expected 64 hex chars, got {}",s.len());
        unhex(s).with_context(||format!("invalid hex in {field}"))?.try_into().map_err(|_|anyhow::anyhow!("invalid {field} length"))
    }
    // At pinned Pearl rpcserver.go, coinbasetxn.Hash is TxHash(), not
    // WitnessHash(); TxID is left at its empty zero value. Normal
    // transactions.Hash IS WitnessHash(), so never fallback for them.
    fn coinbase_id(v:&Value)->Result<[u8;32]>{
        if let Some(id)=v["txid"].as_str().filter(|s|!s.is_empty()){
            return hash(id,"coinbasetxn.txid");
        }
        hash(strfield(v,"hash")?,"coinbasetxn.hash (Pearl legacy TxHash)")
    }
    pub fn parser_test()->Result<()>{
        let id="0123456789abcdef".repeat(4);
        let legacy=json!({"txid":"","hash":id});
        let modern=json!({"txid":id,"hash":"ff".repeat(32)});
        ensure!(coinbase_id(&legacy)?==coinbase_id(&modern)?,"coinbase fallback mismatch");
        ensure!(coinbase_id(&json!({"txid":"bad","hash":id})).is_err(),"malformed explicit txid accepted");
        ensure!(coinbase_id(&json!({"txid":"","hash":""})).is_err(),"empty hash accepted");
        ensure!(coinbase_id(&json!({"hash":"gg".repeat(32)})).is_err(),"invalid hex accepted");
        println!("[POOL_PARSER_TEST] legacy_empty_txid modern_txid malformed_hash PASS");Ok(())
    }
    fn strfield<'a>(v:&'a Value,k:&str)->Result<&'a str>{v[k].as_str().with_context(||format!("missing template {k}"))}
    fn template(n:&Node)->Result<(IncompleteBlockHeader,BlockHeader,String,u64)>{
        let v=n.rpc("getblocktemplate",&[r#"{"capabilities":["coinbasetxn"]}"#])?;
        ensure!(v["requiredcertversion"].as_u64()==Some(4),"node not on V4");
        let prev=strfield(&v,"previousblockhash")?.to_string();
        let parent=BlockHeader::from_bytes(&unhex(v["ancestorheaders"][0].as_str().context("ancestorheaders missing")?)?)?;
        let mut tx=vec![coinbase_id(&v["coinbasetxn"])?];
        for x in v["transactions"].as_array().context("transactions missing")?{tx.push(hash(strfield(x,"txid")?,"transactions[].txid")?);}
        for x in &mut tx{x.reverse();}
        while tx.len()>1{
            if tx.len()%2!=0{tx.push(*tx.last().unwrap());}
            tx=tx.chunks_exact(2).map(|x|{
                let mut v=[0u8;64];v[..32].copy_from_slice(&x[0]);v[32..].copy_from_slice(&x[1]);
                let a=Sha256::digest(v);let b=Sha256::digest(a);<[u8;32]>::from(b)
            }).collect();
        }
        let mut merkle=tx[0];merkle.reverse();
        let h=IncompleteBlockHeader{version:v["version"].as_u64().context("version")?.try_into()?,
            prev_block:hash(&prev,"previousblockhash")?,merkle_root:merkle,timestamp:v["curtime"].as_u64().context("curtime")?.try_into()?,
            nbits:u32::from_str_radix(strfield(&v,"bits")?,16)?};
        ensure!(h.prev_block==parent.block_hash(),"ancestor does not match live node tip");
        Ok((h,parent,prev,v["height"].as_u64().context("height")?))
    }
    fn send(s:&mut TcpStream,v:&Value)->Result<()>{serde_json::to_writer(&mut *s,v)?;s.write_all(b"\n")?;s.flush()?;Ok(())}
    fn recv(r:&mut BufReader<TcpStream>)->Result<Value>{
        let mut s=String::new();ensure!(r.read_line(&mut s)?>0,"peer disconnected");
        ensure!(s.len()<=16384,"oversized message");Ok(serde_json::from_str(&s)?)
    }

    struct Child25{child:std::process::Child,input:std::process::ChildStdin,output:BufReader<std::process::ChildStdout>}
    impl Child25{
        fn new(engine:&Path,flag:&str,id:i32)->Result<Self>{
            let mut child=Command::new(engine).arg(flag).arg(id.to_string()).stdin(std::process::Stdio::piped()).stdout(std::process::Stdio::piped()).spawn()?;
            let input=child.stdin.take().context("child stdin")?;let output=BufReader::new(child.stdout.take().context("child stdout")?);
            Ok(Self{child,input,output})
        }
        fn quant(&mut self,e:&[u8],f:&[u8],v:&[u8],row:&[[u32;3]],m:usize,n:usize,seq:usize)->Result<Vec<u8>>{
            use std::io::Read;
            ensure!(m<=10240&&n==4096&&e.len()==m*32&&f.len()==n*32&&v.len()==m*n&&row.len()==m,"quant pipe shape");
            writeln!(self.input,"Q {m} {seq} {}",usize::from(seq==0))?;self.input.write_all(e)?;self.input.write_all(f)?;self.input.write_all(v)?;
            let mut meta=Vec::with_capacity(m*12);for r in row{for x in r{meta.extend_from_slice(&x.to_le_bytes());}}
            self.input.write_all(&meta)?;self.input.flush()?;
            if seq==0{let mut data=vec![0u8;m*n];self.output.read_exact(&mut data)?;Ok(data)}
            else{let mut ack=[0];self.output.read_exact(&mut ack)?;ensure!(ack[0]==0xa7,"resident quant ack");Ok(Vec::new())}
        }
        fn bind_job(&mut self,seq:usize)->Result<()>{
            use std::io::Read;
            writeln!(self.input,"F {seq}")?;self.input.flush()?;
            let mut ack=[0];self.output.read_exact(&mut ack)?;ensure!(ack[0]==0xa7,"bind job ack");Ok(())
        }
        fn scan_batch(&mut self,jobs:&[(usize,PathBuf)])->Result<()>{
            ensure!(!jobs.is_empty()&&jobs.len()<=BATCH28,"bad scan batch size");
            writeln!(self.input,"B {}",jobs.len())?;
            for (seq,path) in jobs{
                let path=path.to_str().context("non-UTF8 path")?;
                ensure!(!path.contains('\n')&&!path.contains('\r'),"invalid job path");
                writeln!(self.input,"{seq} {path}")?;
            }
            self.input.flush()?;
            loop{let mut line=String::new();ensure!(self.output.read_line(&mut line)?>0,"GPU scan process exited");print!("{line}");if line.starts_with("[GPU_DONE25] "){return Ok(());}}
        }
    }
    impl Drop for Child25{fn drop(&mut self){let _=self.child.kill();let _=self.child.wait();}}
    struct Prepared25{seq:usize,path:PathBuf,tip:String,trees:production::Trees,prepare_s:f64}
    struct Ack25{seq:usize,a:usize,r:usize,s:usize,verify_s:f64}
    fn server(mut sock:TcpStream,node:Node,root:PathBuf,id:i32,gpu:std::sync::Arc<std::sync::Mutex<Child25>>)->Result<()>{
        use std::sync::mpsc::sync_channel;
        let (ready_tx,ready_rx)=sync_channel::<Result<Prepared25>>(BATCH28);
        let (verify_tx,verify_rx)=sync_channel::<Prepared25>(16);
        // All acknowledgments are retained until the client drains them; no
        // verification result is lost, and the bounded pending queue backpressures.
        let (ack_tx,ack_rx)=std::sync::mpsc::channel::<Result<Ack25>>();
        let mut r=BufReader::new(sock.try_clone()?);
        std::thread::scope(|scope|->Result<()>{
            let pn=node.clone();
            let producer=scope.spawn(move||{
                let mut state=production::Prep25::default();
                let mut template_cache:Option<(Instant,(IncompleteBlockHeader,BlockHeader,String,u64))>=None;
                for seq in 0..=ROUNDS{
                    let j=(||->Result<Prepared25>{
                        let now=Instant::now();
                        if template_cache.as_ref().map_or(true,|(t,_)|t.elapsed()>Duration::from_millis(500)){template_cache=Some((Instant::now(),template(&pn)?));}
                        let (h,parent,tip,height)=template_cache.as_ref().unwrap().1.clone();
                        let path=root.join(format!("worker-{id}")).join(format!("job-{seq}"));
                        let trees=production::live25(&path,h,parent,SHARE_BITS,seq==0,true,&mut state,|e,f,v,rows,m,n|{
                            let start=Instant::now();let mut child=gpu.lock().map_err(|_|anyhow::anyhow!("GPU context lock poisoned"))?;
                            let wait=start.elapsed().as_secs_f64();let out=child.quant(e,f,v,rows,m,n,seq)?;
                            println!("[GPU_QUEUE26] worker={id} op=quant lock_wait_s={wait:.6}");Ok(out)
                        })?;
                        gpu.lock().map_err(|_|anyhow::anyhow!("GPU lock poisoned"))?.bind_job(seq)?;
                        let prepare_s=now.elapsed().as_secs_f64();
                        println!("[POOL_JOB25] worker={id} seq={seq} height={height} tip={tip} prepare_s={prepare_s:.6}");
                        Ok(Prepared25{seq,path,tip,trees,prepare_s})
                    })();
                    let failed=j.is_err();if ready_tx.send(j).is_err()||failed{break;}
                }
            });
            let rx=std::sync::Arc::new(std::sync::Mutex::new(verify_rx));
            let mut verifiers=Vec::new();
            for vworker in 0..VERIFY_THREADS28{
                let rx=rx.clone();let ack_tx=ack_tx.clone();let vn=node.clone();
                verifiers.push(scope.spawn(move||{
                    loop{
                        let j=match rx.lock(){Ok(r)=>match r.recv(){Ok(j)=>j,Err(_)=>break},Err(_)=>break};
                    let answer=(||->Result<Ack25>{
                        let start=Instant::now();
                        let (a,b)=production::verify25(&j.trees,&j.path,id,SHARE_BITS)?;
                        let current=vn.rpc("getbestblockhash",&[])?;
                        let stale=current.as_str()!=Some(j.tip.as_str());
                        let (a,r,s)=if stale{(0,b,a)}else{(a,b,0)};
                        let verify_s=start.elapsed().as_secs_f64();
                        for name in ["a.bin","b.bin","gpu-strips.bin"]{let f=j.path.join(name);if f.exists(){fs::remove_file(f)?;}}
                        println!("[POOL_SHARE28] worker={id} verify_lane={vworker} seq={} accepted={a} rejected={r} stale={s} verify_s={verify_s:.6}",j.seq);
                        Ok(Ack25{seq:j.seq,a,r,s,verify_s})
                    })();
                        if ack_tx.send(answer).is_err(){break;}
                    }
                }));
            }
            drop(rx);drop(ack_tx);
            // Dropping the receiver/sender on any error unblocks the scoped
            // producer and verifier before the thread scope joins.
            let result=(||->Result<()>{
                let mut seq=0;
                while seq<=ROUNDS{
                    let count=if seq==0{1}else{BATCH28.min(ROUNDS+1-seq)};
                    let req=recv(&mut r)?;ensure!(req["op"]=="getbatch"&&req["seq"].as_u64()==Some(seq as u64),"unexpected getbatch");
                    let mut jobs=Vec::new();let mut msg=Vec::new();
                    for jseq in seq..seq+count{
                        let j=ready_rx.recv().context("producer disconnected")??;ensure!(j.seq==jseq,"queue sequence mismatch");
                        msg.push(json!({"seq":j.seq,"path":j.path,"prepare_s":j.prepare_s}));jobs.push(j);
                    }
                    send(&mut sock,&json!({"op":"batch","jobs":msg}))?;
                    let sub=recv(&mut r)?;ensure!(sub["op"]=="submitbatch"&&sub["seq"].as_u64()==Some(seq as u64),"duplicate/out-of-order submit");
                    for j in jobs{verify_tx.send(j).map_err(|_|anyhow::anyhow!("verifier disconnected"))?;}
                    send(&mut sock,&json!({"op":"queued","seq":seq}))?;
                    seq+=count;
                }
                let mut ordered=std::collections::BTreeMap::new();
                for seq in 0..=ROUNDS{
                    let req=recv(&mut r)?;ensure!(req["op"]=="ack"&&req["seq"].as_u64()==Some(seq as u64),"bad ack request");
                    while !ordered.contains_key(&seq){
                        let a=ack_rx.recv().context("verifier result missing")??;
                        ensure!(a.seq>=seq&&a.seq<=ROUNDS&&!ordered.contains_key(&a.seq),"duplicate/invalid verifier ack");
                        ordered.insert(a.seq,a);
                    }
                    let a=ordered.remove(&seq).context("ordered ack missing")?;
                    send(&mut sock,&json!({"op":"ack","accepted":a.a,"rejected":a.r,"stale":a.s,"verify_s":a.verify_s}))?;
                }
                Ok(())
            })();
            drop(ready_rx);drop(verify_tx);drop(ack_rx);
            producer.join().map_err(|_|anyhow::anyhow!("producer panic"))?;
            for verifier in verifiers{verifier.join().map_err(|_|anyhow::anyhow!("verifier panic"))?;}
            result
        })
    }
    fn worker(mut s:TcpStream,gpu_child:std::sync::Arc<std::sync::Mutex<Child25>>,id:i32)->Result<()>{
        let mut r=BufReader::new(s.try_clone()?);

        let mut mode=String::new();
        let mut accepted=0u64;let mut rejected=0u64;let mut stale=0u64;
        let mut gpu=0.0;let mut prepare=0.0;let mut verify=0.0;let mut queue_wait=0.0;
        let mac=(production::M*production::N*production::K)as f64;
        let mut measured=Instant::now();
        let mut seq=0;
        while seq<=ROUNDS{
            if seq==1{measured=Instant::now();}
            let now=Instant::now();send(&mut s,&json!({"op":"getbatch","seq":seq}))?;
            let j=recv(&mut r)?;ensure!(j["op"]=="batch","bad batch response");
            let arr=j["jobs"].as_array().context("batch jobs")?;
            let count=if seq==0{1}else{BATCH28.min(ROUNDS+1-seq)};
            ensure!(arr.len()==count,"wrong batch size");
            let wait=now.elapsed().as_secs_f64();let mut jobs=Vec::new();
            for (i,item) in arr.iter().enumerate(){ensure!(item["seq"].as_u64()==Some((seq+i)as u64),"bad batch sequence");jobs.push((seq+i,PathBuf::from(strfield(item,"path")?)));}
            let start=Instant::now();
            {let mut child=gpu_child.lock().map_err(|_|anyhow::anyhow!("GPU lock poisoned"))?;
                println!("[GPU_QUEUE27] worker={id} op=batch lock_wait_s={:.6}",start.elapsed().as_secs_f64());child.scan_batch(&jobs)?;}
            let batch_wall=start.elapsed().as_secs_f64();
            for ((jseq,path),item) in jobs.iter().zip(arr){
                let stats=fs::read_to_string(path.join("worker-stats.txt"))?;let mut fields=stats.split_whitespace();
                mode=fields.next().context("missing selected mode")?.to_string();let ms:f64=fields.next().context("missing GPU elapsed")?.parse()?;
                ensure!(ms>0.0&&ms.is_finite(),"bad GPU timing");
                println!("[MINER_ROUND28] worker={id} seq={jseq} calibration={} backend={mode} gpu_ms={ms:.6}",*jseq==0);
                if *jseq>0{gpu+=ms/1000.0;prepare+=item["prepare_s"].as_f64().unwrap_or(0.0);}
            }
            send(&mut s,&json!({"op":"submitbatch","seq":seq}))?;
            let a=recv(&mut r)?;ensure!(a["op"]=="queued"&&a["seq"].as_u64()==Some(seq as u64),"missing queued ack");
            println!("[MINER_BATCH28] worker={id} seq={seq} jobs={count} queue_wait_s={wait:.6} batch_wall_s={batch_wall:.6}");
            if seq>0{queue_wait+=wait;}seq+=count;
        }
        let scan_wall=measured.elapsed().as_secs_f64();
        for seq in 0..=ROUNDS{
            send(&mut s,&json!({"op":"ack","seq":seq}))?;
            let a=recv(&mut r)?;ensure!(a["op"]=="ack","missing verified ack");
            if seq>0{accepted+=a["accepted"].as_u64().context("accepted")?;rejected+=a["rejected"].as_u64().context("rejected")?;stale+=a["stale"].as_u64().context("stale")?;verify+=a["verify_s"].as_f64().unwrap_or(0.0);}
            else{ensure!(a["rejected"].as_u64()==Some(0)&&a["stale"].as_u64()==Some(0),"calibration share rejected/stale");}
        }
        let wall=measured.elapsed().as_secs_f64();
        println!("[MINER_SUMMARY28] worker={id} backend={mode} fresh_jobs={ROUNDS} tiles={} accepted={accepted} rejected={rejected} stale={stale} gpu_TMAC_s={:.6} wall_TMAC_s={:.6} tiles_s={:.3} prepare_s={prepare:.6} verify_s={verify:.6} queue_wait_s={queue_wait:.6} scan_wall_s={scan_wall:.6} wall_s={wall:.6} gpu_scan_duty_pct={:.3} scope=local_share_test_no_block_submission",ROUNDS*production::TILES,mac*ROUNDS as f64/gpu/1e12,mac*ROUNDS as f64/wall/1e12,production::TILES as f64*ROUNDS as f64/wall,100.0*gpu/wall);
        ensure!(rejected==0&&stale==0,"rejected or stale shares");Ok(())
    }
    pub fn run(config:&Path,root:&Path,engine:&Path)->Result<()>{
        let node=Node::open(config)?;
        let (_,_,tip,height)=template(&node)?;
        println!("[POOL_NODE] connected=127.0.0.1:18334 height={height} requiredcertversion=4 tip={tip}");
        let mut busy=0;
        for _ in 0..3{
            match Command::new("nvidia-smi.exe").args(["--query-gpu=utilization.gpu","--format=csv,noheader,nounits"]).output(){
                Ok(o) if o.status.success()=>{
                    let x=String::from_utf8_lossy(&o.stdout);
                    if x.lines().filter_map(|s|s.trim().parse::<u32>().ok()).any(|x|x>=80){busy+=1;}
                },
                _=>{println!("[PREFLIGHT27] nvidia-smi unavailable; telemetry gate not enforced");break;}
            }
            std::thread::sleep(Duration::from_millis(250));
        }
        ensure!(busy<3,"GPU sustained busy before launch; close other miners and rerun");
        println!("[PREFLIGHT27] sustained_busy_samples={busy}/3 PASS");
        let o=Command::new(engine).arg("--list-gpus").output()?;
        ensure!(o.status.success(),"GPU discovery failed");
        let list=String::from_utf8(o.stdout)?;
        print!("{list}");
        let ids:Vec<i32>=list.lines().filter_map(|x|x.strip_prefix("GPU23 ordinal=")).filter_map(|x|x.split_whitespace().next()?.parse().ok()).collect();
        ensure!(!ids.is_empty(),"no supported SM89/SM120 GPU");
        let listener=TcpListener::bind("127.0.0.1:3333").context("cannot bind local pool port 3333")?;
        println!("[POOL_LISTEN] 127.0.0.1:3333 protocol=local-v28-jsonl prefetch=8 batch=8 verify_lanes=3 async_verify=1 persistent_gpu=1 single_context=1 resident_operands=1 rounds_per_gpu={ROUNDS} calibration=1");
        let mut pairs=Vec::new();
        for id in ids{
            let client=TcpStream::connect("127.0.0.1:3333")?;
            let (server,_)=listener.accept()?;
            for sock in [&client,&server]{sock.set_nodelay(true)?;sock.set_read_timeout(Some(Duration::from_secs(1800)))?;sock.set_write_timeout(Some(Duration::from_secs(30)))?;}
            pairs.push((id,client,server));
        }
        std::thread::scope(|scope|->Result<()>{
            let mut handles=Vec::new();
            for (id,client,srv) in pairs{
                let n=node.clone();let dir=root.to_path_buf();
                let gpu=std::sync::Arc::new(std::sync::Mutex::new(Child25::new(engine,"--gpu-loop26",id)?));
                let prep=gpu.clone();
                handles.push(scope.spawn(move||server(srv,n,dir,id,prep)));
                handles.push(scope.spawn(move||worker(client,gpu,id)));
            }
            let mut ok=true;
            for x in handles{
                match x.join(){Ok(Ok(()))=>{},Ok(Err(e))=>{eprintln!("[POOL_ERROR] {e:#}");ok=false;},Err(_)=>{eprintln!("[POOL_ERROR] thread panic");ok=false;}}
            }
            ensure!(ok,"local mining session failed");Ok(())
        })?;
        println!("[POOL_FINAL] PASS (official PlainProof share validation; no ZK/block submission)");
        Ok(())
    }
}

fn main()->Result<()>{
    let args:Vec<String>=std::env::args().collect();
    match args.get(1).map(String::as_str){
        Some("resident-test27") if args.len()==3 => production::resident_test27(Path::new(&args[2])),
        Some("cache-test25") if args.len()==3 => production::cache_test25(Path::new(&args[2])),
        Some("local-parser-test") if args.len()==2 => local23::parser_test(),
        Some("local-run") if args.len()==5 => local23::run(Path::new(&args[2]),Path::new(&args[3]),Path::new(&args[4])),
        Some("scan-generate") if args.len()==3 => production::generate_scan(Path::new(&args[2])),
        Some("scan-verify") if args.len()==4 => production::check(Path::new(&args[2]),Path::new(&args[3])),
        Some("scan-check-shares") if args.len()==4 => {production::check_live(Path::new(&args[2]),Path::new(&args[3]))?;Ok(())},
        Some("generate") if args.len()==4 => generate(Path::new(&args[2]),args[3].parse()?),
        Some("verify") if args.len()==4 => verify(Path::new(&args[2]),Path::new(&args[3])),
        _ => anyhow::bail!("usage: ada_v4_bridge generate DIR COUNT | verify DIR GPU_RESULTS")
    }
}
