//! Windows Ada V4 pool miner. Only CUDA SM89 MODE18 supplies production work.
use anyhow::{Context,Result,ensure,bail};
use base64::{Engine as _,engine::general_purpose::STANDARD};
use serde_json::{Value,json};
use rand::{TryRngCore,rngs::OsRng};
use std::{
    collections::BTreeSet,
    ffi::OsString,
    fs,
    io::{self,BufRead,BufReader,Read,Write},
    net::{TcpStream,ToSocketAddrs},
    path::{Path,PathBuf},
    process::{Child,ChildStdin,ChildStdout,Command,Stdio},
    sync::{Arc,Mutex,mpsc},
    thread,
    time::{Duration,Instant},
};
use zk_pow::v4::api::{
    noise::OperandNoise,
    primitives::{BlockHeader,IncompleteBlockHeader},
    proof_utils::nbits_to_difficulty,
    verify::ada_online_support::{self as work,MACS,TILES,K},
};

const POOL:&str="prl-test.suprnova.cc:3390";
const MAX_READ:usize=256*1024;
const MAX_WRITE:usize=2*1024*1024;
const ACK:Duration=Duration::from_secs(30);
const IO_DEADLINE:Duration=Duration::from_secs(30);

#[derive(Debug)]
struct PoolFault(&'static str);
impl std::fmt::Display for PoolFault{fn fmt(&self,f:&mut std::fmt::Formatter<'_>)->std::fmt::Result{f.write_str(self.0)}}
impl std::error::Error for PoolFault{}

#[derive(Clone)]
struct Job{ id:String, header:IncompleteBlockHeader, parent:BlockHeader, bits:u32 }
impl Job{
    fn same(&self,r:&Self)->bool{
        self.id==r.id&&self.header.to_bytes()==r.header.to_bytes()&&self.parent.to_bytes()==r.parent.to_bytes()&&self.bits==r.bits
    }
    fn parse(v:&Value)->Result<Self>{
        ensure!(v.is_object(),"expected named V4 mining.notify");
        let versions=[v.get("required_cert_version"),v.get("cert_version")];
        let version=|x:&Value|x.as_u64().or_else(||x.as_str()?.parse().ok());
        ensure!(versions.iter().any(Option::is_some)&&versions.into_iter().flatten().all(|x|version(x)==Some(4)),"missing or non-V4 certificate version");
        let id=v["job_id"].as_str().context("missing job id")?;
        ensure!(!id.is_empty()&&id.len()<=128&&id.bytes().all(|b|b.is_ascii_graphic()),"invalid job id");
        let header=IncompleteBlockHeader::from_bytes(&hex(v["header"].as_str().context("missing header")?,76)?)?;
        let bits=target_to_bits(&hex(v["target"].as_str().context("missing share target")?,32)?)?;
        let ancestors=v["ancestor_headers"].as_array().context("missing ancestor chain")?;
        ensure!(!ancestors.is_empty()&&ancestors.len()<=4,"invalid number of ancestors");
        let mut child=header;
        let mut parent=None;
        for x in ancestors{
            let s=x.as_str().context("ancestor not string")?;
            let b=if s.len()==216 {hex(s,108)?} else {STANDARD.decode(s).context("invalid ancestor encoding")?};
            ensure!(b.len()==108,"invalid ancestor byte length");
            let p=BlockHeader::from_bytes(&b)?;
            ensure!(child.prev_block==p.block_hash(),"ancestor linkage mismatch");
            if parent.is_none(){parent=Some(p);}
            child=p.incomplete;
        }
        Ok(Self{id:id.into(),header,parent:parent.context("missing parent")?,bits})
    }
}
fn hex(s:&str,n:usize)->Result<Vec<u8>>{
    ensure!(s.is_ascii()&&s.len()==2*n,"invalid hex length");
    (0..n).map(|i|u8::from_str_radix(&s[i*2..i*2+2],16).context("invalid hex")).collect()
}
fn target_to_bits(t:&[u8])->Result<u32>{
    ensure!(t.len()==32,"wrong share target length");
    let p=t.iter().position(|&x|x!=0).context("zero target")?;
    let mut size=32-p;
    let mut m=0u32;
    for j in 0..3{m=(m<<8)|u32::from(t.get(p+j).copied().unwrap_or(0));}
    if m&0x800000!=0{m>>=8;size+=1;}
    let bits=((size as u32)<<24)|m;
    ensure!(!nbits_to_difficulty(bits).is_zero(),"zero compact target");
    Ok(bits)
}
fn compact(v:&Value)->Option<u32>{
    let b=if let Some(n)=v.as_u64(){u32::try_from(n).ok()?}
         else{u32::from_str_radix(v.as_str()?.trim_start_matches("0x"),16).ok()?};
    if b>>24>33 || b&0x00800000!=0 || nbits_to_difficulty(b).is_zero(){None}else{Some(b)}
}
fn explicit_difficulty(v:&Value)->Option<u32>{
    if let Some(s)=v.get("target").and_then(Value::as_str){
        return hex(s,32).ok().and_then(|v|target_to_bits(&v).ok());
    }
    if let Some(x)=v.get("share_bits").or_else(||v.get("nbits")){return compact(x);}
    // Upstream Stratum calls this "difficulty", but documents [compact nbits].
    // Never guess a float/human difficulty or interpret a generic integer field.
    v.as_array().filter(|a|a.len()==1).and_then(|a|compact(&a[0]))
}
struct Wire{ socket:TcpStream, rx:Vec<u8>, next_id:u64, epoch:u64, current:Option<Job> }
impl Wire{
    fn open(pool:&str)->Result<Self>{
        let mut stream=None;
        for addr in pool.to_socket_addrs().map_err(|_|PoolFault("pool DNS failed"))?.take(8){
            if let Ok(s)=TcpStream::connect_timeout(&addr,Duration::from_secs(5)){stream=Some(s);break;}
        }
        let socket=stream.ok_or(PoolFault("could not connect to the chosen testnet pool"))?;
        socket.set_nodelay(true)?;
        socket.set_read_timeout(Some(Duration::from_millis(10)))?;
        socket.set_write_timeout(Some(Duration::from_secs(5)))?;
        Ok(Self{socket,rx:Vec::new(),next_id:0,epoch:0,current:None})
    }
    fn send(&mut self,method:&str,params:Value)->Result<u64>{
        self.next_id=self.next_id.checked_add(1).context("request id overflow")?;
        let mut out=serde_json::to_vec(&json!({"id":self.next_id,"method":method,"params":params}))?;
        ensure!(out.len()<MAX_WRITE,"outgoing frame exceeds limit");
        out.push(b'\n');self.socket.write_all(&out).map_err(|_|PoolFault("pool write failed"))?;
        Ok(self.next_id)
    }
    fn pop(&mut self)->Result<Option<Value>>{
        if let Some(i)=self.rx.iter().position(|&b|b==b'\n'){
            ensure!(i<=MAX_READ,"oversize pool frame");
            let line:Vec<_>=self.rx.drain(..=i).collect();
            let v=serde_json::from_slice::<Value>(&line).map_err(|_|anyhow::anyhow!("invalid pool JSON frame"))?;
            ensure!(v.is_object(),"pool frame is not an object");
            return Ok(Some(v));
        }
        ensure!(self.rx.len()<=MAX_READ,"oversize partial pool frame"); Ok(None)
    }
    fn read(&mut self)->Result<Option<Value>>{
        if let Some(v)=self.pop()?{return Ok(Some(v));}
        let mut b=[0u8;8192];
        match self.socket.read(&mut b){
            Ok(0)=>return Err(PoolFault("pool disconnected").into()),
            Ok(n)=>{self.rx.extend_from_slice(&b[..n]);self.pop()},
            Err(e) if matches!(e.kind(),io::ErrorKind::WouldBlock|io::ErrorKind::TimedOut)=>Ok(None),
            Err(_)=>Err(PoolFault("pool read failed").into())
        }
    }
    fn advance(&mut self,reason:&str)->Result<()>{
        self.epoch=self.epoch.checked_add(1).context("epoch overflow")?;
        if let Some(j)=&self.current{
            // Never print the raw job ID, which is an untrusted server string.
            println!("[ADA_JOB] epoch={} cert=4 share_nbits={:08x} reason={reason}",self.epoch,j.bits);
        }else{println!("[ADA_JOB_WAIT] epoch={} reason={reason}",self.epoch);}
        Ok(())
    }
    fn notice(&mut self,v:&Value)->Result<()>{
        match v["method"].as_str(){
            Some("mining.notify")=>{
                match Job::parse(&v["params"]){
                    Ok(j)=>{
                        if self.current.as_ref().is_none_or(|old|!old.same(&j)){
                            self.current=Some(j);self.advance("notify")?;
                        }
                    }
                    Err(e)=>{self.current=None;self.advance("invalid_notify")?;eprintln!("[ADA_NOTIFY_REJECT] {e}");}
                }
            }
            Some("mining.set_difficulty"|"mining.set_target")=>{
                let new=explicit_difficulty(&v["params"]);
                match (new,&mut self.current){
                    (Some(bits),Some(j)) if j.bits!=bits=>{j.bits=bits;self.advance("share_target")?;}
                    (Some(_),_)=>{}
                    (None,_)=>{self.current=None;self.advance("unknown_target_wait_notify")?;}
                }
            }
            Some("client.reconnect"|"mining.reconnect")=>return Err(PoolFault("pool requested reconnect; reconnect only to configured endpoint").into()),
            _=>{}
        }
        Ok(())
    }
    fn ack(&mut self,id:u64)->Result<Value>{
        let t=Instant::now();
        while t.elapsed()<ACK{
            if let Some(v)=self.read()?{
                if v["id"].as_u64()==Some(id)&&v.get("method").is_none(){return Ok(v);}
                self.notice(&v)?;
            }
        }
        Err(PoolFault("pool acknowledgement timeout (not counted as a rejection)").into())
    }
    fn ready(&mut self)->Result<bool>{
        // Full nonblocking drain, including buffered messages. If flooded or
        // a frame is still incomplete, do not issue work or a stale share.
        self.socket.set_nonblocking(true)?;
        let r=(||{
            for _ in 0..128{
                if let Some(v)=self.pop()?{self.notice(&v)?; continue;}
                let mut b=[0u8;8192];
                match self.socket.read(&mut b){
                    Ok(0)=>return Err(PoolFault("pool disconnected").into()),
                    Ok(n)=>self.rx.extend_from_slice(&b[..n]),
                    Err(e) if e.kind()==io::ErrorKind::WouldBlock=>return Ok(self.rx.is_empty()),
                    Err(_)=>return Err(PoolFault("pool read readiness failed").into()),
                }
            }
            Ok(false)
        })();
        self.socket.set_nonblocking(false)?;
        r
    }
}
#[derive(Clone)]
struct Settings{pool:String,wallet:String,worker:String,password:String,gpu:u32,seconds:u64}
const HELP:&str="Pearl-Ada.exe --wallet ADDRESS [--worker NAME] [--pool HOST:PORT] [--gpu ORDINAL] [--seconds N]\nDefault: prl-test.suprnova.cc:3390; SM89 only. PEARL_WALLET and PEARL_POOL_PASS can be set instead of putting secrets on the command line. Use Ctrl+C to stop.";
fn settings()->Result<Option<Settings>>{
    let mut args=std::env::args().skip(1);
    let mut s=Settings{pool:POOL.into(),wallet:std::env::var("PEARL_WALLET").unwrap_or_default(),
        worker:"Ada-FP8".into(),password:std::env::var("PEARL_POOL_PASS").unwrap_or_else(|_|"x".into()),gpu:0,seconds:0};
    while let Some(k)=args.next(){
        if k=="--help"||k=="-h"{println!("{HELP}");return Ok(None);}
        if k=="--version"{println!("Pearl-Ada-Online 1 (CUDA SM89, payload ABI 1 / pipe v1, cert=4)");return Ok(None);}
        let v=args.next().context("option value missing")?;
        match k.as_str(){
            "--wallet"=>s.wallet=v,"--worker"=>s.worker=v,"--pool"=>s.pool=v,
            "--gpu"=>s.gpu=v.parse().context("invalid GPU ordinal")?,
            "--seconds"=>s.seconds=v.parse().context("invalid duration")?,
            _=>bail!("unknown option; see --help"),
        }
    }
    let ascii=|x:&str,n:usize|!x.is_empty()&&x.len()<=n&&x.bytes().all(|b|b.is_ascii_graphic());
    ensure!(ascii(&s.wallet,256),"set a valid testnet wallet using PEARL_WALLET or --wallet");
    ensure!(ascii(&s.worker,64)&&ascii(&s.password,256),"invalid worker or pool password");
    ensure!(ascii(&s.pool,255)&&!s.pool.contains("://")&&s.pool.rsplit_once(':').is_some_and(|(h,p)|!h.is_empty()&&p.parse::<u16>().is_ok_and(|v|v>0)),"pool must be the named-parameter V4 testnet endpoint HOST:PORT");
    ensure!(s.gpu<=31&&s.seconds<=86400,"GPU index or session duration out of range");
    Ok(Some(s))
}
struct Scratch(PathBuf);
impl Scratch{
    fn create()->Result<Self>{
        let base=std::env::temp_dir();
        for _ in 0..8{
            let mut n=[0;16];OsRng.try_fill_bytes(&mut n).context("OS entropy unavailable")?;
            let dir=base.join(format!("pearl-ada-{:032x}",u128::from_le_bytes(n)));
            match fs::create_dir(&dir){
                Ok(())=>return Ok(Self(dir)),
                Err(e) if e.kind()==io::ErrorKind::AlreadyExists=>continue,
                Err(e)=>return Err(e.into())
            }
        }bail!("could not allocate private work directory")
    }
}
impl Drop for Scratch{fn drop(&mut self){let _=fs::remove_dir_all(&self.0);}}
struct Gpu{ child:Arc<Mutex<Child>>, input:ChildStdin, output:BufReader<ChildStdout>, backend:Option<String> }
impl Gpu{
    fn start(exe:&Path,idx:u32)->Result<Self>{
        let mut child=Command::new(exe).arg("--gpu-loop-online89").arg(idx.to_string())
            .env_remove("PEARL_WALLET").env_remove("PEARL_POOL_PASS")
            .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::inherit()).spawn()
            .context("could not start packaged CUDA host adapter")?;
        let input=child.stdin.take().context("missing CUDA stdin")?;
        let output=BufReader::new(child.stdout.take().context("missing CUDA stdout")?);
        Ok(Self{child:Arc::new(Mutex::new(child)),input,output,backend:None})
    }
    fn io<T>(&mut self, f:impl FnOnce(&mut ChildStdin,&mut BufReader<ChildStdout>)->Result<T>)->Result<T>{
        let child=self.child.clone();
        let (tx,rx)=mpsc::sync_channel(1);
        thread::scope(|s|{
            s.spawn(move||{
                if matches!(rx.recv_timeout(IO_DEADLINE),Err(mpsc::RecvTimeoutError::Timeout)){
                    eprintln!("[ADA_CUDA_TIMEOUT] terminating only this miner CUDA subprocess");
                    if let Ok(mut child)=child.lock(){let _=child.kill();}
                }
            });
            let r=f(&mut self.input,&mut self.output);
            let _=tx.send(()); r
        })
    }
    fn handshake(&mut self)->Result<()>{
        self.io(|w,r|{
            w.write_all(b"P 0\n")?;w.flush()?;
            let mut receipt=[0u8;40];
            r.read_exact(&mut receipt).context("payload is missing the online v1 capability handshake")?;
            ensure!(&receipt[..8]==b"ADAPONL1","wrong CUDA online protocol magic");
            let field=|i:usize|u32::from_le_bytes(receipt[8+4*i..12+4*i].try_into().expect("fixed handshake width"));
            ensure!(field(0)==1&&field(1)>0&&[field(2),field(3),field(4),field(5),field(6)]==[1600,10240,4096,16,32]&&field(7)&7==7,
                "incompatible CUDA production payload: pipe/geometry/admission capabilities");
            println!("[ADA_PAYLOAD] c_abi=1 pipe={} algorithm={} sm=89 geometry=1600x10240x4096 tile=16x32 gates=0x{:x}",field(0),field(1),field(7));
            Ok(())
        })
    }
    fn quant(&mut self,seq:u32,rows:usize,raw:&[u8],no:&OperandNoise,meta:&[[u32;3]],admission:bool)->Result<Vec<u8>>{
        ensure!(raw.len()==rows*K&&no.e.len()==rows*32&&no.f.len()==K*32&&meta.len()==rows,"CUDA quantization input length mismatch");
        let payload:Vec<u8>=meta.iter().flat_map(|r|r.iter().flat_map(|x|x.to_le_bytes())).collect();
        self.io(|w,r|{
            writeln!(w,"Q {rows} {seq} {}",u8::from(admission))?;
            w.write_all(&no.e)?;w.write_all(&no.f)?;w.write_all(raw)?;w.write_all(&payload)?;w.flush()?;
            if admission{let mut out=vec![0;rows*K];r.read_exact(&mut out)?;Ok(out)}
            else{Self::ack_io(r)?;Ok(Vec::new())}
        })
    }
    fn ack_io(r:&mut BufReader<ChildStdout>)->Result<()>{
        let mut b=[0u8];r.read_exact(&mut b)?;
        ensure!(b[0]==0xa7,"incorrect CUDA resident acknowledgement");Ok(())
    }
    fn stage(&mut self,cmd:char,seq:u32)->Result<()>{
        self.io(|w,r|{writeln!(w,"{cmd} {seq}")?;w.flush()?;Self::ack_io(r)})
    }
    fn scan(&mut self,seq:u32,path:&Path,admission:bool)->Result<()>{
        let path=path.to_str().context("Windows temporary path is not Unicode; choose an ASCII TEMP path")?;
        // The retained C/C++ payload has narrow std::ifstream path handling.
        ensure!(path.is_ascii()&&!path.contains(['\r','\n']),"set TEMP to an ASCII Windows path");
        let mode=self.io(|w,r|{
            writeln!(w,"B 1\n{seq} {path}")?;w.flush()?;
            let mut admitted=false;
            for _ in 0..128{
                let mut line=String::new();
                ensure!((&mut *r).take(8193).read_line(&mut line)?>0&&line.len()<=8192&&line.ends_with('\n'),"CUDA worker ended or returned an invalid receipt");
                if line.starts_with("[ADA_CUDA_ADMISSION] "){
                    let fields:Vec<_>=line.split_whitespace().collect();
                    admitted=fields.last()==Some(&"PASS")&&fields.contains(&"all_tiles=32000")&&fields.contains(&"official_samples=16")&&fields.contains(&"exact_hit_sets=1")&&fields.contains(&"digest_disabled_hits=1");
                }
                if let Some(mode)=line.trim_end().strip_prefix("[ADA_DONE_V1] "){
                    ensure!(!mode.is_empty()&&mode.len()<=96&&mode.bytes().all(|b|b.is_ascii_alphanumeric()||b"_.-".contains(&b))&&(!admission||admitted),
                        "invalid CUDA production backend receipt or missing real-job gate");
                    return Ok(mode.to_owned());
                }
                // Filter file paths and all unknown stdout instead of copying them to logs.
                if ["[SCAN_GATE] ","[SCAN_RESOURCE24] ","[ADA_CUDA_ADMISSION] ","[SCAN_QUEUE28] "].iter().any(|tag|line.starts_with(tag)){
                    print!("{line}");
                }
            }
            bail!("CUDA worker produced no bounded completion receipt")
        })?;
        if admission{println!("[ADA_BACKEND] name={mode}");self.backend=Some(mode);}
        else{ensure!(self.backend.as_ref()==Some(&mode),"active CUDA backend changed after admission");}
        Ok(())
    }
}
impl Drop for Gpu{fn drop(&mut self){if let Ok(mut c)=self.child.lock(){let _=c.kill();let _=c.wait();}}}
#[derive(Default)]
struct Stats{work:u64,stale_jobs:u64,hits:u64,policy:u64,verified:u64,stale_shares:u64,limited:u64,sent:u64,accepted:u64,rejected:u64,unknown:u64}
impl Stats{
    fn log(&self,secs:f64,epoch:u64){
        println!("[ADA_LIVE] epoch={epoch} wall_s={secs:.3} online_TMAC_s={:.6} valid_groups={} stale_groups={} digest_hits={} policy_skips={} locally_verified={} stale_shares={} rate_limited={} submitted={} accepted={} rejected={} unknown={}",self.work as f64*MACS as f64/1e12/secs.max(0.001),self.work,self.stale_jobs,self.hits,self.policy,self.verified,self.stale_shares,self.limited,self.sent,self.accepted,self.rejected,self.unknown);
    }
}
fn code(r:&Value)->Option<i64>{r["error"]["code"].as_i64().or_else(||r["error"].get(0)?.as_i64())}
fn hit_file(path:&Path,idx:u32)->Result<Vec<u8>>{
    let p=path.join(format!("gpu-{idx}.bin"));
    ensure!(fs::metadata(&p)?.len()<=36*TILES as u64,"oversize CUDA hit file");
    let r=fs::read(p)?;ensure!(r.len()%36==0&&r.len()<=36*TILES,"invalid CUDA hit file");
    let mut seen=BTreeSet::new();
    for hit in r.chunks_exact(36){
        let id=u32::from_le_bytes(hit[..4].try_into()?) as usize;
        ensure!(id<TILES&&seen.insert(id),"CUDA duplicate or out-of-range hit");
    }
    Ok(r)
}
fn session(s:&Settings,engine:&Path,start:Instant,session_id:u64,stats:&mut Stats)->Result<()>{
        let mut gpu=Gpu::start(engine,s.gpu)?;
        gpu.handshake()?; // Require actual SM89 and the exact pipe contract before any login.
        let mut wire=Wire::open(&s.pool)?;
        wire.epoch=session_id.checked_mul(1u64<<32).context("session epoch overflow")?;
        let rid=wire.send("mining.authorize",json!({"wallet":s.wallet,"worker":s.worker,"pass":s.password,"agent":"Pearl-Ada-Online/1","encoding":["plain"]}))?;
        let ack=wire.ack(rid)?;
        ensure!(ack["result"]==true&&ack["error"].is_null(),"pool authorization rejected; code={:?}",code(&ack));
        ensure!(ack["encoding"].is_null()||ack["encoding"]=="plain","pool chose unsupported proof encoding");
        println!("[ADA_POOL_READY] cert=4 encoding=plain network=testnet peer={}",s.pool);
        let mut cache=work::Resident::default();
        let mut sequence=0u32;
        let mut admitted=false;
        let mut next_send=None;
        let mut last_job=Instant::now();
        let mut last_log=Instant::now();
        while s.seconds==0||start.elapsed()<Duration::from_secs(s.seconds){
            if !wire.ready()?||wire.current.is_none(){
                if let Some(v)=wire.read()?{wire.notice(&v)?;}
                ensure!(last_job.elapsed()<Duration::from_secs(90),"no valid V4 work available");
                continue;
            }
            let job=wire.current.clone().context("missing authorized V4 job")?;
            let epoch=wire.epoch;
            last_job=Instant::now();
            sequence=sequence.checked_add(1).context("worker sequence overflow")?;
            let dir=Scratch::create()?;
            let t=Instant::now();
            let committed=work::prepare(job.header,job.parent,job.bits,&dir.0,!admitted,&mut cache,
                |m,raw,no,meta,cal|gpu.quant(sequence,m,raw,no,meta,cal))?;
            let prepare_us=t.elapsed().as_micros();
            gpu.stage('F',sequence)?;
            if !wire.ready()?||wire.epoch!=epoch{
                gpu.stage('D',sequence)?;
                stats.stale_jobs+=1;
                println!("[ADA_STALE] epoch={epoch} stage=post_prepare credited=0");
                continue;
            }
            let t=Instant::now();
            gpu.scan(sequence,&dir.0,!admitted)?;
            let gpu_batch_us=t.elapsed().as_micros();
            if !admitted{
                admitted=true;
                println!("[ADA_ADMISSION] epoch={epoch} gpu_all_tiles={TILES} official_samples=16 credit=0 PASS");
                continue;
            }
            let t=Instant::now();
            committed.check_resident(&dir.0)?;
            let hits=hit_file(&dir.0,s.gpu)?;
            let verify_samples_us=t.elapsed().as_micros();
            let count=hits.len()/36;
            stats.hits+=count as u64;
            if !wire.ready()?||wire.epoch!=epoch{
                stats.stale_jobs+=1;stats.stale_shares+=count as u64;
                println!("[ADA_STALE] epoch={epoch} stage=post_scan hits={count} credited=0");
                continue;
            }
            let mut verify_shares_us=0u128;
            let mut submit_us=0u128;
            for rec in hits.chunks_exact(36){
                if !wire.ready()?||wire.epoch!=epoch{stats.stale_shares+=1;continue;}
                let id=u32::from_le_bytes(rec[..4].try_into()?) as usize;
                let t=Instant::now();
                let bytes=committed.proof_bytes(id,&rec[4..])?;
                verify_shares_us+=t.elapsed().as_micros();
                let Some(bytes)=bytes else{stats.policy+=1;continue;};
                stats.verified+=1;
                if next_send.is_some_and(|d|Instant::now()<d){stats.limited+=1;continue;}
                let params=json!({"job_id":job.id,"plain_proof":STANDARD.encode(bytes)});
                if !wire.ready()?||wire.epoch!=epoch{stats.stale_shares+=1;continue;}
                let t=Instant::now();
                let rid=match wire.send("mining.submit",params){Ok(id)=>id,Err(e)=>{stats.unknown+=1;return Err(e);}};
                next_send=Some(Instant::now()+Duration::from_secs(2));
                stats.sent+=1;
                let reply=match wire.ack(rid){Ok(x)=>x,Err(e)=>{stats.unknown+=1;return Err(e);}};
                submit_us+=t.elapsed().as_micros();
                if reply["result"]==true&&reply["error"].is_null(){
                    stats.accepted+=1;println!("[ADA_SHARE] epoch={epoch} result=accepted");
                }else{
                    stats.rejected+=1;let c=code(&reply);
                    println!("[ADA_SHARE] epoch={epoch} result=rejected code={c:?}");
                    ensure!(c==Some(21),"locally verified share rejected by pool (non-stale code)");
                }
            }
            if !wire.ready()?||wire.epoch!=epoch{
                stats.stale_jobs+=1;
                println!("[ADA_STALE] epoch={epoch} stage=post_verification credited=0");
                continue;
            }
            stats.work+=1;
            println!("[ADA_GROUP] epoch={epoch} seq={sequence} macs={MACS} hits={count} prepare_us={prepare_us} gpu_batch_us={gpu_batch_us} verify_samples_us={verify_samples_us} verify_shares_us={verify_shares_us} submit_us={submit_us}");
            if last_log.elapsed()>=Duration::from_secs(5){stats.log(start.elapsed().as_secs_f64(),wire.epoch);last_log=Instant::now();}
        }
        stats.log(start.elapsed().as_secs_f64(),wire.epoch);Ok(())
}
fn run(s:Settings,engine:PathBuf)->Result<()>{
    let start=Instant::now();
    let deadline=(s.seconds!=0).then(||start+Duration::from_secs(s.seconds));
    let mut stats=Stats::default();
    let mut session_id=0u64;
    let mut delay=1;
    loop{
        let previous=stats.work;
        match session(&s,&engine,start,session_id,&mut stats){
            Ok(())=>return Ok(()),
            Err(e) if e.is::<PoolFault>()=>{
                if stats.work>previous{delay=1;}
                let Some(next_id)=session_id.checked_add(1) else{bail!("session number overflow")};
                ensure!(next_id<=u32::MAX as u64,"session number overflow");
                session_id=next_id;
                stats.log(start.elapsed().as_secs_f64(),session_id<<32);
                let mut pause=Duration::from_secs(delay);
                if let Some(d)=deadline{
                    pause=pause.min(d.saturating_duration_since(Instant::now()));
                    if pause.is_zero(){return Ok(());}
                }
                println!("[ADA_RECONNECT] session={session_id} delay_s={} unacknowledged_proofs_not_replayed=1",pause.as_secs());
                thread::sleep(pause);
                if deadline.is_some_and(|d|Instant::now()>=d){return Ok(());}
                delay=(delay*2).min(15);
            }
            Err(e)=>{stats.log(start.elapsed().as_secs_f64(),session_id<<32);return Err(e);}
        }
    }
}
fn main()->Result<()>{
    let Some(s)=settings()? else{return Ok(());};
    ensure!(cfg!(target_os="windows"),"online release requires Windows x64 mode");
    let parent=std::env::current_exe()?.parent().context("standalone miner must have a home directory")?.to_path_buf();
    let exe=parent.join(OsString::from("fp8-engine.exe"));
    ensure!(exe.is_file()&&parent.join("fp8-payload.dll").is_file(),"extract all three binaries together");
    run(s,exe)
}
