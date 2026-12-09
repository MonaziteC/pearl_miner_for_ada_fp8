//! Windows Ada cert-v4 miner with a version-neutral CUDA SM89 pipe-v1 contract.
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
    sync::{Arc,Mutex,mpsc,atomic::{AtomicU64,Ordering}},
    thread,
    time::{Duration,Instant},
};
use zk_pow::v4::api::{
    noise::OperandNoise,
    primitives::{BlockHeader,IncompleteBlockHeader},
    proof_utils::nbits_to_difficulty,
    verify::ada_online_support::{self as work,MACS,TILES,K},
};

#[path="ada_online_console/mod.rs"]
mod ui;
macro_rules! trace {
    ($($arg:tt)*)=>{ui::detail(format_args!($($arg)*))}
}

#[path="ada_online_pipeline/state.rs"]
mod pipeline_state;
#[path="ada_online_pipeline/abba.rs"]
mod pipeline_abba;
#[path="ada_online_pipeline/run.rs"]
mod pipeline;

const POOL:&str="prl-test.suprnova.cc:3390";
const MAX_READ:usize=256*1024;
const MAX_WRITE:usize=2*1024*1024;
const ACK:Duration=Duration::from_secs(30);
const IO_DEADLINE:Duration=Duration::from_secs(30);

#[derive(Debug)]
struct PoolFault{
    stage:&'static str,
    reason:&'static str,
    elapsed_us:u128,
    kind:Option<io::ErrorKind>,
    os_code:Option<i32>,
}
impl PoolFault{
    fn event(stage:&'static str,reason:&'static str,start:Instant)->Self{
        Self{stage,reason,elapsed_us:start.elapsed().as_micros(),kind:None,os_code:None}
    }
    fn io(stage:&'static str,reason:&'static str,start:Instant,e:io::Error)->Self{
        Self{kind:Some(e.kind()),os_code:e.raw_os_error(),..Self::event(stage,reason,start)}
    }
}
impl std::fmt::Display for PoolFault{
    fn fmt(&self,f:&mut std::fmt::Formatter<'_>)->std::fmt::Result{
        write!(f,"stage={} reason={} elapsed_us={} io_kind={:?} os_code={:?}",
            self.stage,self.reason,self.elapsed_us,self.kind,self.os_code)
    }
}
impl std::error::Error for PoolFault{}

// Absent and JSON-null method are both response frames. Notifications never
// become acknowledgements even if a pool sends an unexpected numeric id.
fn matches_reply(v:&Value,id:u64)->bool{
    v["id"].as_u64()==Some(id)&&matches!(v.get("method"),None|Some(Value::Null))
}

#[cfg(test)]
mod wire_reply_tests{
    use super::*;
    #[test]
    fn distinguishes_replies_from_notifications(){
        for (raw,want) in [
            (r#"{"id":1,"result":true,"error":null}"#, true),
            (r#"{"id":1,"method":null,"result":true,"error":null}"#, true),
            (r#"{"id":1,"method":null,"result":false,"error":{"code":21}}"#, true),
            (r#"{"id":2,"method":null,"result":true}"#, false),
            (r#"{"id":"1","result":true}"#, false),
            (r#"{"id":1,"method":"mining.notify","params":{}}"#, false),
            (r#"{"id":1,"method":false,"result":true}"#, false),
            (r#"{"method":null,"result":true}"#, false),
        ]{
            let parsed:Value=serde_json::from_str(raw).unwrap();
            assert_eq!(matches_reply(&parsed,1),want);
        }
    }
}

#[derive(Clone)]
struct Job{ id:String, header:IncompleteBlockHeader, parent:BlockHeader, bits:u32 }
impl Job{
    fn same(&self,r:&Self)->bool{
        self.id==r.id&&self.header.to_bytes()==r.header.to_bytes()&&self.parent.to_bytes()==r.parent.to_bytes()&&self.bits==r.bits
    }
    fn match_id(&self)->String{
        // Comparable across fresh processes when the authenticated pool
        // work and effective target really match. Never log raw Job values.
        let mut h=blake3::Hasher::new_derive_key("Pearl Ada performance match fingerprint v1");
        h.update(&(self.id.len() as u32).to_le_bytes());
        h.update(self.id.as_bytes());
        h.update(&self.header.to_bytes());
        h.update(&self.parent.to_bytes());
        h.update(&self.bits.to_le_bytes());
        h.finalize().to_hex()[..32].to_owned()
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
struct Wire{ socket:TcpStream, rx:Vec<u8>, next_id:u64, epoch:u64, last_valid_epoch:Option<u64>, current:Option<Job>, pipeline_epoch:Option<Arc<AtomicU64>> }
impl Wire{
    fn open(pool:&str)->Result<Self>{
        ui::phase(ui::Phase::Connecting);
        trace!("[ADA_NET] stage=dns status=begin");
        let dns=Instant::now();
        let addrs:Vec<_>=pool.to_socket_addrs().map_err(|e|PoolFault::io("dns","resolution_failed",dns,e))?.collect();
        let n4=addrs.iter().filter(|a|a.is_ipv4()).count();
        trace!("[ADA_NET] stage=dns status=ok elapsed_us={} ipv4={} ipv6={} attempt_limit=8",dns.elapsed().as_micros(),n4,addrs.len()-n4);
        let started=Instant::now();
        let mut last=None;
        let mut stream=None;
        // Preserve the resolver's mixed IPv4/IPv6 order and the original bound.
        for (index,addr) in addrs.into_iter().take(8).enumerate(){
            ensure!(!ui::stopping(),"shutdown requested");
            let family=if addr.is_ipv4(){"ipv4"}else{"ipv6"};
            let attempt=index+1;
            trace!("[ADA_NET] stage=tcp status=begin family={family} attempt={attempt}");
            let t=Instant::now();
            match TcpStream::connect_timeout(&addr,Duration::from_secs(5)){
                Ok(s)=>{
                    trace!("[ADA_NET] stage=tcp status=ok family={family} attempt={attempt} elapsed_us={}",t.elapsed().as_micros());
                    stream=Some(s);break;
                }
                Err(e)=>{
                    let fault=PoolFault::io("tcp","connect_failed",t,e);
                    trace!("[ADA_NET] status=error family={family} attempt={attempt} {fault}");
                    last=Some(fault);
                }
            }
        }
        let socket=stream.ok_or_else(||last.unwrap_or_else(||PoolFault::event("tcp","no_addresses",started)))?;
        let t=Instant::now();
        let setup=(||->io::Result<()>{
            socket.set_nodelay(true)?;
            socket.set_read_timeout(Some(Duration::from_millis(10)))?;
            socket.set_write_timeout(Some(Duration::from_secs(5)))?;
            Ok(())
        })();
        if let Err(e)=setup{
            let fault=PoolFault::io("tcp_options","socket_setup_failed",t,e);
            // Same fatal outcome as V1 rather than introducing retries here.
            trace!("[ADA_NET] status=error {fault}");
            bail!("{fault}");
        }
        Ok(Self{socket,rx:Vec::new(),next_id:0,epoch:0,last_valid_epoch:None,current:None,pipeline_epoch:None})
    }
    fn send(&mut self,method:&str,params:Value)->Result<u64>{
        self.next_id=self.next_id.checked_add(1).context("request id overflow")?;
        let mut out=serde_json::to_vec(&json!({"id":self.next_id,"method":method,"params":params}))?;
        ensure!(out.len()<MAX_WRITE,"outgoing frame exceeds limit");
        out.push(b'\n');
        let auth=method=="mining.authorize";
        let stage=if auth{"authorize_write"}else{"submit_write"};
        if auth{trace!("[ADA_NET] stage=authorize_write status=begin");}
        let t=Instant::now();
        self.socket.write_all(&out).map_err(|e|PoolFault::io(stage,"socket_write_failed",t,e))?;
        if auth{trace!("[ADA_NET] stage=authorize_write status=ok elapsed_us={}",t.elapsed().as_micros());}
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
    fn read(&mut self,stage:&'static str,started:Instant)->Result<Option<Value>>{
        if let Some(v)=self.pop()?{return Ok(Some(v));}
        let mut b=[0u8;8192];
        match self.socket.read(&mut b){
            Ok(0)=>Err(PoolFault::event(stage,"remote_eof",started).into()),
            Ok(n)=>{self.rx.extend_from_slice(&b[..n]);self.pop()},
            Err(e) if matches!(e.kind(),io::ErrorKind::WouldBlock|io::ErrorKind::TimedOut)=>Ok(None),
            Err(e)=>Err(PoolFault::io(stage,"socket_read_failed",started,e).into())
        }
    }
    fn advance(&mut self,reason:&str)->Result<()>{
        if let Some(gate)=&self.pipeline_epoch{gate.store(0,Ordering::Release);}
        self.epoch=self.epoch.checked_add(1).context("epoch overflow")?;
        if let Some(j)=&self.current{
            self.last_valid_epoch=Some(self.epoch);
            // Never print the raw job ID, which is an untrusted server string.
            trace!("[ADA_JOB] epoch={} cert=4 share_nbits={:08x} match_id={} reason={reason}",self.epoch,j.bits,j.match_id());
        }else{trace!("[ADA_JOB_WAIT] epoch={} reason={reason}",self.epoch);}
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
                    Err(e)=>{self.current=None;self.advance("invalid_notify")?;trace!("[ADA_NOTIFY_REJECT] {e}");}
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
            Some("client.reconnect"|"mining.reconnect")=>return Err(PoolFault::event("notify","pool_requested_reconnect",Instant::now()).into()),
            _=>{}
        }
        Ok(())
    }
    fn ack(&mut self,id:u64,stage:&'static str)->Result<Value>{
        let t=Instant::now();
        let auth=stage=="authorize_read";
        if auth{trace!("[ADA_NET] stage=authorize_read status=begin deadline_ms={}",ACK.as_millis());}
        while t.elapsed()<ACK{
            ensure!(!ui::stopping(),"shutdown requested");
            if let Some(v)=self.read(stage,t)?{
                if matches_reply(&v,id){
                    if auth{trace!("[ADA_NET] stage=authorize_read status=received elapsed_us={}",t.elapsed().as_micros());}
                    return Ok(v);
                }
                self.notice(&v)?;
            }
        }
        Err(PoolFault::event(stage,"ack_deadline",t).into())
    }
    fn ready(&mut self)->Result<bool>{
        // Full nonblocking drain, including buffered messages. If flooded or
        // a frame is still incomplete, do not issue work or a stale share.
        self.socket.set_nonblocking(true)?;
        let t=Instant::now();
        let r=(||{
            for _ in 0..128{
                if let Some(v)=self.pop()?{self.notice(&v)?; continue;}
                let mut b=[0u8;8192];
                match self.socket.read(&mut b){
                    Ok(0)=>return Err(PoolFault::event("job_poll","remote_eof",t).into()),
                    Ok(n)=>self.rx.extend_from_slice(&b[..n]),
                    Err(e) if e.kind()==io::ErrorKind::WouldBlock=>return Ok(self.rx.is_empty()),
                    Err(e)=>return Err(PoolFault::io("job_poll","socket_read_failed",t,e).into()),
                }
            }
            Ok(false)
        })();
        self.socket.set_nonblocking(false)?;
        if let Some(gate)=&self.pipeline_epoch{
            gate.store(if matches!(&r,Ok(true))&&self.current.is_some(){self.epoch}else{0},Ordering::Release);
        }
        r
    }
}
#[derive(Clone)]
struct Settings{pool:String,wallet:String,worker:String,password:String,gpu:u32,seconds:u64,serial:bool}
const HELP:&str="Pearl-Ada.exe --wallet ADDRESS [--worker NAME] [--pool HOST:PORT] [--gpu ORDINAL] [--seconds N] [--serial]\nDefault: prl-test.suprnova.cc:3390; SM89 only. --serial keeps the original synchronous control. PEARL_WALLET and PEARL_POOL_PASS can be set instead of putting secrets on the command line. Use Ctrl+C to stop.";
fn settings()->Result<Option<Settings>>{
    let mut args=std::env::args().skip(1);
    let mut s=Settings{pool:POOL.into(),wallet:std::env::var("PEARL_WALLET").unwrap_or_default(),
        worker:"Ada-FP8".into(),password:std::env::var("PEARL_POOL_PASS").unwrap_or_else(|_|"x".into()),gpu:0,seconds:0,serial:false};
    while let Some(k)=args.next(){
        if k=="--help"||k=="-h"{println!("{HELP}");return Ok(None);}
        if k=="--version"{println!("Pearl-Ada-Online 1.3.0-compatible (CUDA SM89, payload ABI 1 / pipe v1, cert=4)");return Ok(None);}
        if k=="--check-pipe-contract"{
            let path=args.next().context("contract fixture path missing")?;
            ensure!(args.next().is_none(),"only one contract fixture path is permitted");
            let mut bytes=Vec::with_capacity(41);
            fs::File::open(path)?.take(41).read_to_end(&mut bytes)?;
            let pin=PayloadContract::parse(&bytes)?;
            println!("PIPE_CONTRACT PASS pipe=1 revision={} gates=0x{:x} scope=frame_only",pin.revision,pin.gates);
            return Ok(None);
        }
        if k=="--serial"{s.serial=true;continue;}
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
// The original hash-bound engine checks C ABI 1 before creating the child
// GPU context. P0 authenticates the separate wire/geometry/capability contract.
#[derive(Copy,Clone,Debug,PartialEq,Eq)]
struct PayloadContract{revision:u32,gates:u32}
impl PayloadContract{
    fn parse(receipt:&[u8])->Result<Self>{
        ensure!(receipt.len()==40&&&receipt[..8]==b"ADAPONL1","wrong CUDA online protocol magic or width");
        let field=|i:usize|u32::from_le_bytes(receipt[8+4*i..12+4*i].try_into().expect("fixed handshake width"));
        ensure!(field(0)==1&&field(1)!=0&&[field(2),field(3),field(4),field(5),field(6)]==[1600,10240,4096,16,32]&&field(7)&7==7,
            "incompatible CUDA production payload: pipe/geometry/admission capabilities");
        Ok(Self{revision:field(1),gates:field(7)})
    }
    fn verify_stable(self,reported:Self)->Result<()>{
        ensure!(self==reported,"active CUDA revision or capabilities changed within a session");
        Ok(())
    }
}
fn pin_backend(current:&mut Option<String>,next:String,admission:bool)->Result<()>{
    ensure!(!next.is_empty()&&next.len()<=96&&next.bytes().all(|b|b.is_ascii_alphanumeric()||b"_.-".contains(&b)),
        "invalid CUDA backend identifier");
    if admission{
        ensure!(current.is_none(),"backend already pinned in this session");
        *current=Some(next);
    }else{ensure!(current.as_ref()==Some(&next),"active CUDA backend changed after admission");}
    Ok(())
}
struct Gpu{ child:Arc<Mutex<Child>>, input:ChildStdin, output:BufReader<ChildStdout>, contract:Option<PayloadContract>, backend:Option<String>, stderr_join:Option<thread::JoinHandle<()>> }
impl Gpu{
    fn start(exe:&Path,idx:u32)->Result<Self>{
        let mut child=Command::new(exe).arg("--gpu-loop-online89").arg(idx.to_string())
            .env_remove("PEARL_WALLET").env_remove("PEARL_POOL_PASS")
            .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn()
            .context("could not start packaged CUDA host adapter")?;
        let input=child.stdin.take().context("missing CUDA stdin")?;
        let output=BufReader::new(child.stdout.take().context("missing CUDA stdout")?);
        let stderr=child.stderr.take().context("missing CUDA stderr")?;
        let stderr_join=thread::spawn(move||{
            let mut r=BufReader::new(stderr);
            let mut row=Vec::new();
            loop{
                row.clear();
                match r.read_until(b'\n',&mut row){
                    Ok(0)=>break,
                    Ok(_)=>trace!("{}",String::from_utf8_lossy(&row).trim_end_matches(['\n','\r'])),
                    Err(e)=>{trace!("[ADA_CUDA_LOG_ERROR] kind={:?} os_code={:?}",e.kind(),e.raw_os_error());break;}
                }
            }
        });
        Ok(Self{child:Arc::new(Mutex::new(child)),input,output,contract:None,backend:None,stderr_join:Some(stderr_join)})
    }
    fn io<T>(&mut self, f:impl FnOnce(&mut ChildStdin,&mut BufReader<ChildStdout>)->Result<T>)->Result<T>{
        let child=self.child.clone();
        let (tx,rx)=mpsc::sync_channel(1);
        thread::scope(|s|{
            s.spawn(move||{
                let deadline=Instant::now()+IO_DEADLINE;
                loop{
                    let left=deadline.saturating_duration_since(Instant::now());
                    if ui::stopping()||left.is_zero(){
                        trace!("[ADA_CUDA_CHILD_STOP] reason={} target=miner_only",if ui::stopping(){"user_cancel"}else{"io_timeout"});
                        if let Ok(mut child)=child.lock(){let _=child.kill();}
                        break;
                    }
                    match rx.recv_timeout(left.min(Duration::from_millis(100))){
                        Ok(())|Err(mpsc::RecvTimeoutError::Disconnected)=>break,
                        Err(mpsc::RecvTimeoutError::Timeout)=>{}
                    }
                }
            });
            let r=f(&mut self.input,&mut self.output);
            let _=tx.send(()); r
        })
    }
    fn exchange_contract(w:&mut ChildStdin,r:&mut BufReader<ChildStdout>)->Result<PayloadContract>{
        w.write_all(b"P 0\n")?;w.flush()?;
        let mut receipt=[0u8;40];
        r.read_exact(&mut receipt).context("payload is missing the online v1 capability handshake")?;
        PayloadContract::parse(&receipt)
    }
    fn handshake(&mut self)->Result<()>{
        ensure!(self.contract.is_none(),"CUDA session already negotiated");
        let pin=self.io(Self::exchange_contract)?;
        trace!("[ADA_PAYLOAD] c_abi=1 pipe=1 algorithm={} sm=89 geometry=1600x10240x4096 tile=16x32 gates=0x{:x}",pin.revision,pin.gates);
        self.contract=Some(pin);
        Ok(())
    }
    fn active(&self)->Result<(u32,&str)>{
        Ok((self.contract.context("CUDA session has no contract")?.revision,
            self.backend.as_deref().context("CUDA session has no admitted backend")?))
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
        let pin=self.contract.context("CUDA scan without a negotiated contract")?;
        let mode=self.io(|w,r|{
            writeln!(w,"B 1\n{seq} {path}")?;w.flush()?;
            let mut admitted=false;
            for _ in 0..128{
                let mut line=String::new();
                ensure!((&mut *r).take(8193).read_line(&mut line)?>0&&line.len()<=8192&&line.ends_with('\n'),"CUDA worker ended or returned an invalid receipt");
                trace!("{}",line.trim_end_matches(['\n','\r']));
                if line.starts_with("[ADA_CUDA_ADMISSION] "){
                    let fields:Vec<_>=line.split_whitespace().collect();
                    admitted=fields.last()==Some(&"PASS")&&fields.contains(&"all_tiles=32000")&&fields.contains(&"official_samples=16")&&fields.contains(&"exact_hit_sets=1")&&fields.contains(&"digest_disabled_hits=1");
                }
                if let Some(mode)=line.trim_end().strip_prefix("[ADA_DONE_V1] "){
                    ensure!(!mode.is_empty()&&mode.len()<=96&&mode.bytes().all(|b|b.is_ascii_alphanumeric()||b"_.-".contains(&b))&&(!admission||admitted),
                        "invalid CUDA production backend receipt or missing real-job gate");
                    // Quote the same child after completion and before any
                    // result can reach workers, within the original I/O deadline.
                    pin.verify_stable(Self::exchange_contract(w,r)?)?;
                    return Ok(mode.to_owned());
                }

            }
            bail!("CUDA worker produced no bounded completion receipt")
        })?;
        pin_backend(&mut self.backend,mode,admission)?;
        if admission{
            let (revision,backend)=self.active()?;
            trace!("[ADA_BACKEND] revision={revision} name={backend}");
        }
        Ok(())
    }
}
impl Drop for Gpu{
    fn drop(&mut self){
        if let Ok(mut c)=self.child.lock(){let _=c.kill();let _=c.wait();}
        if let Some(reader)=self.stderr_join.take(){let _=reader.join();}
    }
}
#[derive(Default)]
struct Stats{work:u64,stale_jobs:u64,hits:u64,policy:u64,verified:u64,stale_shares:u64,limited:u64,sent:u64,accepted:u64,rejected:u64,unknown:u64,last_valid_epoch:Option<u64>}
impl Stats{
    fn update_console(&self){ui::counters(self.work,self.accepted,self.rejected);}
    fn log(&self,secs:f64,current_epoch:Option<u64>){
        let last=current_epoch.or(self.last_valid_epoch);
        let epoch=last.unwrap_or(0);
        let job_seen=u8::from(last.is_some());
        trace!("[ADA_LIVE] epoch={epoch} job_seen={job_seen} wall_s={secs:.3} online_TMAC_s={:.6} valid_groups={} stale_groups={} digest_hits={} policy_skips={} locally_verified={} stale_shares={} rate_limited={} submitted={} accepted={} rejected={} unknown={}",self.work as f64*MACS as f64/1e12/secs.max(0.001),self.work,self.stale_jobs,self.hits,self.policy,self.verified,self.stale_shares,self.limited,self.sent,self.accepted,self.rejected,self.unknown);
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
struct GroupWall{prepare_us:u128,gpu_batch_us:u128,verify_samples_us:u128}
fn settle(cfg:&Settings,wire:&mut Wire,stats:&mut Stats,start:Instant,epoch:u64,sequence:u32,job:&Job,
    committed:&work::Work,hits:Vec<u8>,wall:GroupWall,next_send:&mut Option<Instant>)->Result<()>{
    let GroupWall{prepare_us,gpu_batch_us,verify_samples_us}=wall;
    let open=||!ui::stopping()&&(cfg.serial||cfg.seconds==0||start.elapsed()<Duration::from_secs(cfg.seconds));
    let live=|wire:&mut Wire|->Result<bool>{
        Ok(wire.ready()?&&wire.epoch==epoch&&wire.current.as_ref().is_some_and(|now|now.same(job)))
    };
    let count=hits.len()/36;
    stats.hits+=count as u64;
    if !live(wire)?{
        stats.stale_jobs+=1;stats.stale_shares+=count as u64;
        trace!("[ADA_STALE] epoch={epoch} stage=post_scan hits={count} credited=0");
        return Ok(());
    }
    let mut verify_shares_us=0u128;
    let mut submit_us=0u128;
    for rec in hits.chunks_exact(36){
        if !open(){break;}
        if !live(wire)?{stats.stale_shares+=1;continue;}
        let id=u32::from_le_bytes(rec[..4].try_into()?) as usize;
        let t=Instant::now();
        let bytes=committed.proof_bytes(id,&rec[4..])?;
        verify_shares_us+=t.elapsed().as_micros();
        let Some(bytes)=bytes else{stats.policy+=1;continue;};
        stats.verified+=1;
        if next_send.is_some_and(|d|Instant::now()<d){stats.limited+=1;continue;}
        let params=json!({"job_id":job.id,"plain_proof":STANDARD.encode(bytes)});
        if !open(){break;}
        if !live(wire)?{stats.stale_shares+=1;continue;}
        if !open(){break;}
        let t=Instant::now();
        let rid=match wire.send("mining.submit",params){Ok(id)=>id,Err(e)=>{stats.unknown+=1;return Err(e);}};
        *next_send=Some(Instant::now()+Duration::from_secs(2));
        stats.sent+=1;
        let reply=match wire.ack(rid,"submit_read"){Ok(x)=>x,Err(e)=>{stats.unknown+=1;return Err(e);}};
        submit_us+=t.elapsed().as_micros();
        if reply["result"]==true&&reply["error"].is_null(){
            stats.accepted+=1;stats.update_console();trace!("[ADA_SHARE] epoch={epoch} result=accepted");
        }else{
            stats.rejected+=1;stats.update_console();let c=code(&reply);
            trace!("[ADA_SHARE] epoch={epoch} result=rejected code={c:?}");
            ensure!(c==Some(21),"locally verified share rejected by pool (non-stale code)");
        }
    }
    if !open(){return Ok(());}
    if !live(wire)?{
        stats.stale_jobs+=1;
        trace!("[ADA_STALE] epoch={epoch} stage=post_verification credited=0");
        return Ok(());
    }
    stats.work+=1;stats.update_console();
    trace!("[ADA_GROUP] epoch={epoch} seq={sequence} macs={MACS} hits={count} prepare_us={prepare_us} gpu_batch_us={gpu_batch_us} verify_samples_us={verify_samples_us} verify_shares_us={verify_shares_us} submit_us={submit_us}");
    Ok(())
}
fn session(s:&Settings,engine:&Path,start:Instant,session_id:u64,stats:&mut Stats)->Result<()>{
        ui::phase(ui::Phase::Starting);
        let mut gpu=Gpu::start(engine,s.gpu)?;
        gpu.handshake()?; // Require actual SM89 and the exact pipe contract before any login.
        let mut wire=Wire::open(&s.pool)?;
        wire.epoch=session_id.checked_mul(1u64<<32).context("session epoch overflow")?;
        let result=(||->Result<()>{
        let rid=wire.send("mining.authorize",json!({"wallet":s.wallet,"worker":s.worker,"pass":s.password,"agent":"Pearl-Ada-Online/1","encoding":["plain"]}))?;
        let ack=wire.ack(rid,"authorize_read")?;
        ensure!(ack["result"]==true&&ack["error"].is_null(),"pool authorization rejected; code={:?}",code(&ack));
        ensure!(ack["encoding"].is_null()||ack["encoding"]=="plain","pool chose unsupported proof encoding");
        trace!("[ADA_POOL_READY] cert=4 encoding=plain network=testnet");
        ui::phase(ui::Phase::Waiting);
        let mut cache=work::Resident::default();
        let mut sequence=0u32;
        let mut admitted=false;
        let mut next_send=None;
        let mut last_job=Instant::now();
        let mut last_log=Instant::now();
        while !ui::stopping()&&(s.seconds==0||start.elapsed()<Duration::from_secs(s.seconds)){
            if !wire.ready()?||wire.current.is_none(){
                if let Some(v)=wire.read("job_read",last_job)?{wire.notice(&v)?;}
                ensure!(last_job.elapsed()<Duration::from_secs(90),"no valid V4 work available");
                continue;
            }
            let job=wire.current.clone().context("missing authorized V4 job")?;
            let epoch=wire.epoch;
            ui::phase(if admitted{ui::Phase::Mining}else{ui::Phase::Qualifying});
            last_job=Instant::now();
            sequence=sequence.checked_add(1).context("worker sequence overflow")?;
            let dir=Scratch::create()?;
            let t=Instant::now();
            let committed=work::prepare(job.header,job.parent,job.bits,&dir.0,!admitted,&mut cache,
                |m,raw,no,meta,cal|gpu.quant(sequence,m,raw,no,meta,cal),|message|trace!("{message}"))?;
            let prepare_us=t.elapsed().as_micros();
            gpu.stage('F',sequence)?;
            if !wire.ready()?||wire.epoch!=epoch{
                gpu.stage('D',sequence)?;
                stats.stale_jobs+=1;
                trace!("[ADA_STALE] epoch={epoch} stage=post_prepare credited=0");
                continue;
            }
            let t=Instant::now();
            gpu.scan(sequence,&dir.0,!admitted)?;
            let gpu_batch_us=t.elapsed().as_micros();
            if !admitted{
                admitted=true;
                ui::phase(ui::Phase::Mining);
                trace!("[ADA_ADMISSION] epoch={epoch} gpu_all_tiles={TILES} official_samples=16 credit=0 PASS");
                if !s.serial{return pipeline::run(s,&mut wire,stats,start,gpu,cache,sequence,next_send);}
                let (revision,backend)=gpu.active()?;
                trace!("[ADA_PIPELINE] enabled=0 algorithm={revision} backend={backend}");
                continue;
            }
            let t=Instant::now();
            committed.check_resident(&dir.0)?;
            let hits=hit_file(&dir.0,s.gpu)?;
            let verify_samples_us=t.elapsed().as_micros();
            settle(s,&mut wire,stats,start,epoch,sequence,&job,&committed,hits,
                GroupWall{prepare_us,gpu_batch_us,verify_samples_us},&mut next_send)?;
            if last_log.elapsed()>=Duration::from_secs(5){stats.log(start.elapsed().as_secs_f64(),wire.last_valid_epoch);last_log=Instant::now();}
        }
        stats.log(start.elapsed().as_secs_f64(),wire.last_valid_epoch);Ok(())
        })();
        stats.last_valid_epoch=wire.last_valid_epoch.or(stats.last_valid_epoch);
        result
}
fn run(s:Settings,engine:PathBuf)->Result<()>{
    let start=Instant::now();
    let deadline=(s.seconds!=0).then(||start+Duration::from_secs(s.seconds));
    let mut stats=Stats::default();
    let mut session_id=0u64;
    let mut delay=1;
    loop{
        if ui::stopping(){return Ok(());}
        let previous=stats.work;
        match session(&s,&engine,start,session_id,&mut stats){
            Ok(())=>return Ok(()),
            Err(e) if e.is::<PoolFault>()=>{
                if ui::stopping(){return Ok(());}
                ui::phase(ui::Phase::Reconnecting);
                trace!("[ADA_NET] status=retry session={session_id} {e}");
                if stats.work>previous{delay=1;}
                let Some(next_id)=session_id.checked_add(1) else{bail!("session number overflow")};
                ensure!(next_id<=u32::MAX as u64,"session number overflow");
                session_id=next_id;
                stats.log(start.elapsed().as_secs_f64(),None);
                let mut pause=Duration::from_secs(delay);
                if let Some(d)=deadline{
                    pause=pause.min(d.saturating_duration_since(Instant::now()));
                    if pause.is_zero(){return Ok(());}
                }
                trace!("[ADA_RECONNECT] session={session_id} delay_s={} unacknowledged_proofs_not_replayed=1",pause.as_secs());
                ui::sleep_cancelable(pause);
                if deadline.is_some_and(|d|Instant::now()>=d){return Ok(());}
                delay=(delay*2).min(15);
            }
            Err(e)=>{stats.log(start.elapsed().as_secs_f64(),None);return Err(e);}
        }
    }
}
fn real_main()->Result<bool>{
    let Some(s)=settings()? else{return Ok(true);};
    ensure!(cfg!(target_os="windows"),"online release requires Windows x64 mode");
    let parent=std::env::current_exe()?.parent().context("standalone miner must have a home directory")?.to_path_buf();
    let exe=parent.join(OsString::from("fp8-engine.exe"));
    ensure!(exe.is_file()&&parent.join("fp8-payload.dll").is_file(),"extract all three binaries together");
    let ui=ui::Console::open(s.gpu,&s.wallet,&s.password,MACS).context("cannot open diagnostic log")?;
    let result=run(s,exe);
    let ok=result.is_ok()||ui::stopping();
    if let Err(e)=result{trace!("[ADA_SESSION_END] user_cancelled={} detail={e:#}",u8::from(ui::stopping()));}
    ui.finish(ok,MACS);
    Ok(ok)
}
fn main()->std::process::ExitCode{
    match real_main(){
        Ok(true)=>std::process::ExitCode::SUCCESS,
        Ok(false)=>std::process::ExitCode::FAILURE,
        Err(e)=>{eprintln!("Could not start: {e}");std::process::ExitCode::FAILURE}
    }
}

#[cfg(test)]
mod pipeline_wire_tests{
    use super::*;
    use std::net::TcpListener;
    #[test]
    fn half_frame_blocks_gating_and_new_target_invalidates_old_lease(){
        let listener=TcpListener::bind("127.0.0.1:0").unwrap();
        let socket=TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (mut peer,_)=listener.accept().unwrap();
        let gate=Arc::new(AtomicU64::new(0));
        let job=Job{id:"test-only".into(),header:IncompleteBlockHeader::default(),
            parent:BlockHeader::default(),bits:0x1d00ffff};
        let old=pipeline_state::Key{seq:1,epoch:11,bits:job.bits};
        let mut w=Wire{socket,rx:Vec::new(),next_id:0,epoch:11,last_valid_epoch:Some(11),current:Some(job),
            pipeline_epoch:Some(gate.clone())};
        assert!(w.ready().unwrap());assert_eq!(gate.load(Ordering::Acquire),11);
        peer.write_all(br#"{"method":"mining.set_difficulty","params":{"share_bits":"#).unwrap();
        let end=Instant::now()+Duration::from_secs(2);
        while w.ready().unwrap(){assert!(Instant::now()<end);thread::sleep(Duration::from_millis(1));}
        assert_eq!(w.epoch,11);assert_eq!(gate.load(Ordering::Acquire),0);
        assert!(!old.current(w.epoch,w.current.as_ref().unwrap().bits,false));
        peer.write_all(b"486604735}}\n").unwrap(); // 0x1d00ffbf: changed effective target
        let end=Instant::now()+Duration::from_secs(2);
        while !w.ready().unwrap(){assert!(Instant::now()<end);thread::sleep(Duration::from_millis(1));}
        assert_eq!(w.epoch,12);assert_eq!(gate.load(Ordering::Acquire),12);
        assert_ne!(w.current.as_ref().unwrap().bits,old.bits);
        assert!(!old.current(w.epoch,w.current.as_ref().unwrap().bits,true));
    }
}

#[cfg(test)]
mod payload_contract_tests{
    use super::*;
    fn receipt(revision:u32,pipe:u32,gates:u32,m:u32)->Vec<u8>{
        b"ADAPONL1".iter().copied().chain([pipe,revision,m,10240,4096,16,32,gates].into_iter().flat_map(u32::to_le_bytes)).collect()
    }
    #[test]
    fn arbitrary_positive_revision_and_additional_stable_caps_are_accepted(){
        for r in [60,64,2147483648,u32::MAX]{
            let raw=receipt(r,1,0x80000007,1600);
            let got=PayloadContract::parse(&raw).unwrap();
            assert_eq!(got,PayloadContract{revision:r,gates:0x80000007});
            assert!(got.verify_stable(PayloadContract::parse(&raw).unwrap()).is_ok());
        }
    }
    #[test]
    fn wrong_pipe_geometry_required_capabilities_width_or_magic_fail(){
        for raw in [receipt(0,1,7,1600),receipt(64,2,7,1600),receipt(64,1,3,1600),receipt(64,1,7,1599)]{
            assert!(PayloadContract::parse(&raw).is_err());
        }
        let mut raw=receipt(64,1,7,1600);
        assert!(PayloadContract::parse(&raw[..39]).is_err());
        raw[0]=b'X';assert!(PayloadContract::parse(&raw).is_err());
    }
    #[test]
    fn revision_caps_and_backend_must_not_drift_after_admission(){
        let accepted=PayloadContract::parse(&receipt(64,1,7,1600)).unwrap();
        assert!(accepted.verify_stable(PayloadContract::parse(&receipt(65,1,7,1600)).unwrap()).is_err());
        assert!(accepted.verify_stable(PayloadContract::parse(&receipt(64,1,15,1600)).unwrap()).is_err());
        let mut pin=None;
        assert!(pin_backend(&mut pin,"Blaze99.experimental".into(),false).is_err());
        assert!(pin_backend(&mut pin,"Blaze99.experimental".into(),true).is_ok());
        assert!(pin_backend(&mut pin,"Blaze99.experimental".into(),false).is_ok());
        assert!(pin_backend(&mut pin,"Blaze99.experimental".into(),true).is_err());
        assert!(pin_backend(&mut pin,"Else".into(),false).is_err());
        assert!(pin_backend(&mut None,"unsafe\nmode".into(),true).is_err());
    }
}

#[cfg(test)]
#[test]
fn production_match_fingerprint_includes_effective_target_and_job_identity(){
    let a=Job{id:"fixture".into(),header:IncompleteBlockHeader::default(),parent:BlockHeader::default(),bits:0x1d00ffff};
    let mut b=a.clone();
    assert_eq!(a.match_id(),b.match_id());
    assert_eq!(a.match_id().len(),32);
    assert!(a.match_id().bytes().all(|v|v.is_ascii_hexdigit()));
    b.bits^=1;assert_ne!(a.match_id(),b.match_id());
    b.bits=a.bits;b.id.push('x');assert_ne!(a.match_id(),b.match_id());
}
