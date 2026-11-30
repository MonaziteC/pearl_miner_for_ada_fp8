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
fn main()->Result<()>{
    let args:Vec<String>=std::env::args().collect();
    match args.get(1).map(String::as_str){
        Some("generate") if args.len()==4 => generate(Path::new(&args[2]),args[3].parse()?),
        Some("verify") if args.len()==4 => verify(Path::new(&args[2]),Path::new(&args[3])),
        _ => anyhow::bail!("usage: ada_v4_bridge generate DIR COUNT | verify DIR GPU_RESULTS")
    }
}
