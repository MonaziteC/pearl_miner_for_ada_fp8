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
        verify::{ada_scan_keys,ada_scan_inputs,ada_scan_digest},
    };
    const M:usize=1600;const N:usize=2560;const K:usize=4096;
    const H:usize=16;const W:usize=32;
    const HASH:HashId=HashId::Blake3Chunk1024;
    const TILES:usize=M/H*(N/W);
    struct Trees { av:MerkleTree,as_:MerkleTree,bv:MerkleTree,bs:MerkleTree,header:IncompleteBlockHeader,job:JobParams }
    fn trees(a:&[u8],b:&[u8],header:IncompleteBlockHeader)->Result<Trees>{
        ensure!(a.len()==M*K&&b.len()==N*K,"raw plane length");
        let parent=BlockHeader::default();
        ensure!(header.prev_block==parent.block_hash(),"unexpected parent");
        let scale=|rows:usize| (0..rows*K/BLOCK_SIZE).flat_map(|_|0x3f80u16.to_le_bytes()).collect::<Vec<u8>>();
        let (ka,kb)=ada_scan_keys(&header,&parent);
        let tree=|x:&[u8],key| MerkleTree::with_chunk_len(&HASH.pad(x),key,HASH.chunk_len());
        let job=JobParams{ancestor_header:parent,common:CommonParams{k:K as u32,r:32,quant:Quant::Fp8E4M3Prequant,device:Device::B200},
            operands:Sides{a:OperandParams{num_rows:M as u32,hash_id:HASH,tile_size:H as u32},b:OperandParams{num_rows:N as u32,hash_id:HASH,tile_size:W as u32}},moe:None};
        Ok(Trees{av:tree(a,ka)?,as_:tree(&scale(M),ka)?,bv:tree(b,kb)?,bs:tree(&scale(N),kb)?,header,job})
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
        fs::create_dir_all(dir)?;
        let mut rng=rand::rng();
        let mut random=|n:usize|{let mut x=vec![0;n];for v in &mut x{let q=rng.next_u32();*v=((q&127)as i16+((q>>16)&127)as i16-127)as i8 as u8;}x};
        let a=random(M*K);let b=random(N*K);let parent=BlockHeader::default();
        let header=IncompleteBlockHeader{prev_block:parent.block_hash(),nbits:0x1d0fffff,..Default::default()};
        let now=Instant::now();let t=trees(&a,&b,header)?;
        fs::write(dir.join("header.bin"),header.to_bytes())?;
        fs::write(dir.join("raw-a.bin"),&a)?;fs::write(dir.join("raw-b.bin"),&b)?;
        let (first_a,first_b,key,bound)=ada_scan_inputs(&header,&proof(&t,0,0)?)?;
        let mut qa=Vec::with_capacity(M*K);let mut qb=Vec::with_capacity(N*K);
        for tr in 0..M/H{
            let (x,y,kk,bb)=ada_scan_inputs(&header,&proof(&t,tr,0)?)?;
            ensure!(y==first_b&&kk==key&&bb==bound,"shared commitment inconsistency A");
            qa.extend_from_slice(&x);
        }
        for tc in 0..N/W{
            let (x,y,kk,bb)=ada_scan_inputs(&header,&proof(&t,0,tc)?)?;
            ensure!(x==first_a&&kk==key&&bb==bound,"shared commitment inconsistency B");
            qb.extend_from_slice(&y);
        }
        ensure!(qa.len()==M*K&&qb.len()==N*K,"quantized length");
        fs::write(dir.join("a.bin"),&qa)?;fs::write(dir.join("b.bin"),&qb)?;
        let mut params=Vec::new();params.extend_from_slice(b"PRLSCN01");
        for v in [M,N,K]{params.extend_from_slice(&(v as u32).to_le_bytes());}
        params.extend_from_slice(&key);params.extend_from_slice(&bound);fs::write(dir.join("params.bin"),params)?;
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
        let h=IncompleteBlockHeader::from_bytes(&fs::read(dir.join("header.bin"))?)?;
        let t=trees(&fs::read(dir.join("raw-a.bin"))?,&fs::read(dir.join("raw-b.bin"))?,h)?;
        let data=fs::read(file)?;
        ensure!(data.len()%36==0,"invalid hits record");
        let mut seen=std::collections::HashSet::new();let mut accepted=0usize;let mut rejected=0usize;
        for r in data.chunks_exact(36){
            let id=u32::from_le_bytes(r[..4].try_into()?) as usize;
            ensure!(id<TILES&&seen.insert(id),"invalid/duplicate tile {id}");
            let p=proof(&t,id/(N/W),id%(N/W))?;
            ensure!(ada_scan_digest(&h,&p)?==r[4..36],"GPU digest mismatch at tile {id}");
            match verify_plain_proof(&h,&p,None){Ok(())=>accepted+=1,Err(e)=>{rejected+=1;println!("[SCAN_POLICY_REJECT] tile={id} reason={e:#}");}}
        }
        ensure!(accepted>0,"no officially accepted GPU hits");
        println!("[SCAN_OFFICIAL_VERIFY] hits={} accepted={accepted} rejected={rejected} PASS",seen.len());
        Ok(())
    }
}

fn main()->Result<()>{
    let args:Vec<String>=std::env::args().collect();
    match args.get(1).map(String::as_str){
        Some("scan-generate") if args.len()==3 => production::generate_scan(Path::new(&args[2])),
        Some("scan-verify") if args.len()==4 => production::check(Path::new(&args[2]),Path::new(&args[3])),
        Some("generate") if args.len()==4 => generate(Path::new(&args[2]),args[3].parse()?),
        Some("verify") if args.len()==4 => verify(Path::new(&args[2]),Path::new(&args[3])),
        _ => anyhow::bail!("usage: ada_v4_bridge generate DIR COUNT | verify DIR GPU_RESULTS")
    }
}
