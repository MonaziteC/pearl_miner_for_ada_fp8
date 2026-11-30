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
        verify::{ada_scan_keys,ada_scan_inputs,ada_scan_digest,ada_scan_share_bound},
    };
    pub const M:usize=1600;pub const N:usize=2560;pub const K:usize=4096;
    const H:usize=16;const W:usize=32;
    const HASH:HashId=HashId::Blake3Chunk1024;
    const TILES:usize=M/H*(N/W);
    struct Trees { av:MerkleTree,as_:MerkleTree,bv:MerkleTree,bs:MerkleTree,header:IncompleteBlockHeader,job:JobParams }
    fn trees(a:&[u8],b:&[u8],header:IncompleteBlockHeader,parent:BlockHeader)->Result<Trees>{
        ensure!(a.len()==M*K&&b.len()==N*K,"raw plane length");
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
}


mod local23 {
    use super::*;
    use std::{io::{BufRead,BufReader},net::{TcpListener,TcpStream},path::PathBuf,process::Command,time::Duration};
    use serde_json::{Value,json};
    use sha2::{Sha256,Digest};
    const SHARE_BITS:u32=0x1d00ffff;
    const ROUNDS:usize=5;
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
    fn server(mut sock:TcpStream,node:Node,root:PathBuf,id:i32)->Result<()>{
        let mut r=BufReader::new(sock.try_clone()?);
        for seq in 0..=ROUNDS {
            let req=recv(&mut r)?;ensure!(req["op"]=="getjob"&&req["seq"].as_u64()==Some(seq as u64),"unexpected getjob");
            let path=root.join(format!("worker-{id}")).join(format!("job-{seq}"));
            fs::create_dir_all(&path)?;
            let t=Instant::now();let (h,parent,tip,height)=template(&node)?;
            production::generate_live(&path,h,parent,SHARE_BITS)?;
            let prepare_s=t.elapsed().as_secs_f64();
            println!("[POOL_JOB] worker={id} seq={seq} height={height} tip={tip} share_bits={SHARE_BITS:08x} node_bits={:08x} prepare_s={prepare_s:.6}",h.nbits);
            send(&mut sock,&json!({"op":"job","seq":seq,"path":path,"prepare_s":prepare_s}))?;
            let sub=recv(&mut r)?;
            ensure!(sub["op"]=="submit"&&sub["seq"].as_u64()==Some(seq as u64),"unexpected or duplicate submission");
            let current=node.rpc("getbestblockhash",&[])?;
            let stale=current.as_str()!=Some(tip.as_str());
            let now=Instant::now();
            let (a,b)=production::check_live(&path,&path.join(format!("gpu-{id}.bin")))?;
            let (accepted,rejected,stales)=if stale{(0,b,a)}else{(a,b,0)};
            let verify_s=now.elapsed().as_secs_f64();
            println!("[POOL_SHARE] worker={id} seq={seq} accepted={accepted} rejected={rejected} stale={stales} verify_s={verify_s:.6}");
            send(&mut sock,&json!({"op":"ack","accepted":accepted,"rejected":rejected,"stale":stales,"verify_s":verify_s}))?;
            // Keep results and job metadata but remove large matrix files after verification.
            for name in ["a.bin","b.bin","raw-a.bin","raw-b.bin"]{fs::remove_file(path.join(name))?;}
        }
        Ok(())
    }
    fn worker(mut s:TcpStream,engine:PathBuf,id:i32)->Result<()>{
        let mut r=BufReader::new(s.try_clone()?);
        let mut mode=String::from("AUTO");
        let mut accepted=0u64;let mut rejected=0u64;let mut stale=0u64;
        let mut wall=0.0;let mut gpu=0.0;let mut prepare=0.0;let mut verify=0.0;
        let mac=(production::M*production::N*production::K)as f64;
        for seq in 0..=ROUNDS{
            let now=Instant::now();
            send(&mut s,&json!({"op":"getjob","seq":seq}))?;
            let j=recv(&mut r)?;ensure!(j["op"]=="job"&&j["seq"].as_u64()==Some(seq as u64),"bad pool job");
            let path=PathBuf::from(strfield(&j,"path")?);
            let start=Instant::now();
            let status=Command::new(&engine).arg("--scan-worker").arg(&path).arg(&path).arg(id.to_string()).arg(&mode).status()?;
            ensure!(status.success(),"GPU worker {id} failed");
            let child_s=start.elapsed().as_secs_f64();
            let stats=fs::read_to_string(path.join("worker-stats.txt"))?;
            let mut fields=stats.split_whitespace();
            mode=fields.next().context("missing selected mode")?.to_string();
            let ms:f64=fields.next().context("missing GPU elapsed")?.parse()?;
            ensure!(ms>0.0&&ms.is_finite(),"bad GPU timing");
            send(&mut s,&json!({"op":"submit","seq":seq}))?;
            let a=recv(&mut r)?;ensure!(a["op"]=="ack","missing pool ack");
            let aa=a["accepted"].as_u64().context("accepted")?;let rr=a["rejected"].as_u64().context("rejected")?;let ss=a["stale"].as_u64().context("stale")?;
            let elapsed=now.elapsed().as_secs_f64();
            println!("[MINER_ROUND] worker={id} seq={seq} calibration={} backend={mode} gpu_ms={ms:.6} child_s={child_s:.6} wall_s={elapsed:.6} accepted={aa} rejected={rr} stale={ss}",seq==0);
            if seq>0{accepted+=aa;rejected+=rr;stale+=ss;wall+=elapsed;gpu+=ms/1000.0;prepare+=j["prepare_s"].as_f64().unwrap_or(0.0);verify+=a["verify_s"].as_f64().unwrap_or(0.0);}
        }
        println!("[MINER_SUMMARY] worker={id} backend={mode} fresh_jobs={ROUNDS} tiles={} accepted={accepted} rejected={rejected} stale={stale} gpu_TMAC_s={:.6} wall_TMAC_s={:.6} tiles_s={:.3} prepare_s={prepare:.6} verify_s={verify:.6} wall_s={wall:.6} scope=local_share_test_no_block_submission",ROUNDS*8000,mac*ROUNDS as f64/gpu/1e12,mac*ROUNDS as f64/wall/1e12,8000.0*ROUNDS as f64/wall);
        ensure!(rejected==0&&stale==0,"rejected or stale shares");
        Ok(())
    }
    pub fn run(config:&Path,root:&Path,engine:&Path)->Result<()>{
        let node=Node::open(config)?;
        let (_,_,tip,height)=template(&node)?;
        println!("[POOL_NODE] connected=127.0.0.1:18334 height={height} requiredcertversion=4 tip={tip}");
        let o=Command::new(engine).arg("--list-gpus").output()?;
        ensure!(o.status.success(),"GPU discovery failed");
        let list=String::from_utf8(o.stdout)?;
        print!("{list}");
        let ids:Vec<i32>=list.lines().filter_map(|x|x.strip_prefix("GPU23 ordinal=")).filter_map(|x|x.split_whitespace().next()?.parse().ok()).collect();
        ensure!(!ids.is_empty(),"no supported SM89/SM120 GPU");
        let listener=TcpListener::bind("127.0.0.1:3333").context("cannot bind local pool port 3333")?;
        println!("[POOL_LISTEN] 127.0.0.1:3333 protocol=local-v23-jsonl shared_local_files=1 rounds_per_gpu={ROUNDS} calibration=1");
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
                let n=node.clone();let dir=root.to_path_buf();let eng=engine.to_path_buf();
                handles.push(scope.spawn(move||server(srv,n,dir,id)));
                handles.push(scope.spawn(move||worker(client,eng,id)));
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
