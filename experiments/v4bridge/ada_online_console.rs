//! Terminal summaries and timestamped diagnostic logging. No compute here.
use std::{
    collections::VecDeque,
    fmt,
    fs::{self,File,OpenOptions},
    io::{self,BufWriter,Write},
    path::{Path,PathBuf},
    sync::{Arc,Condvar,Mutex,OnceLock,atomic::{AtomicBool,Ordering},mpsc},
    thread,
    time::{Duration,Instant,SystemTime,UNIX_EPOCH},
};

const INTERVAL:Duration=Duration::from_secs(1);
// Independent NVML producer; the UI can render while a driver query waits.
const SENSOR_INTERVAL:Duration=Duration::from_secs(1);
const SENSOR_FRESH:Duration=Duration::from_secs(3);
const MAX_PENDING:usize=8192;
const MAX_LINE:usize=8192;
static STOP:AtomicBool=AtomicBool::new(false);
static UI:OnceLock<Arc<Shared>>=OnceLock::new();

#[derive(Clone,Copy,Default)]
pub enum Phase{#[default] Starting,Connecting,Waiting,Qualifying,Mining,Reconnecting}
impl Phase{
    fn text(self)->&'static str{
        match self{Self::Starting=>"Starting",Self::Connecting=>"Connecting",Self::Waiting=>"Waiting for work",
            Self::Qualifying=>"Checking first job",Self::Mining=>"Mining",Self::Reconnecting=>"Reconnecting"}
    }
}
#[derive(Clone,Copy,Default)]
struct Counts { groups:u64,accepted:u64,rejected:u64 }
#[derive(Clone,Copy)]
struct Readings{power_mw:Option<u32>,temp_c:Option<u32>,when:Instant}

struct Status{phase:Phase,counts:Counts,sensor:Option<Readings>,closing:bool}
#[derive(Default)]
struct Pending{lines:VecDeque<String>,lost:u64,closing:bool}
struct Shared{
    pending:Mutex<Pending>,log_wake:Condvar,log_failed:AtomicBool,
    status:Mutex<Status>,status_wake:Condvar,
    secrets:Vec<String>,
}
pub struct Console{
    a:Arc<Shared>,written:mpsc::Receiver<bool>,
    console_thread:Option<thread::JoinHandle<()>>,started:Instant,
}
fn sanitize(message:&str,secrets:&[String])->String{
    // Raw JSON/credentials/proofs never enter this queue. These replacements
    // only provide defence in depth for unexpected child diagnostics.
    let mut result=message.to_owned();
    for secret in secrets{result=result.replace(secret,"[redacted]");}
    if result.contains("plain_proof")||result.contains("Bearer "){
        return "[SENSITIVE_LINE_SUPPRESSED]".to_owned();
    }
    result=result.replace(['\r','\n'], " ");
    if result.len()>MAX_LINE{
        let mut n=MAX_LINE;
        while !result.is_char_boundary(n){n-=1;}
        result.truncate(n);
        result.push_str(" [TRUNCATED]");
    }
    result
}
pub fn detail(args:fmt::Arguments<'_>){
    if let Some(a)=UI.get(){
        let line=sanitize(&args.to_string(),&a.secrets);
        if let Ok(mut q)=a.pending.lock(){
            if q.closing{return;}
            if q.lines.len()==MAX_PENDING{q.lost=q.lost.saturating_add(1);}
            else{q.lines.push_back(line);}
            a.log_wake.notify_one();
        }
    }
}
pub fn phase(new:Phase){
    if let Some(a)=UI.get(){if let Ok(mut s)=a.status.lock(){s.phase=new;}}
}
pub fn counters(groups:u64,accepted:u64,rejected:u64){
    if let Some(a)=UI.get(){if let Ok(mut s)=a.status.lock(){s.counts=Counts{groups,accepted,rejected};}}
}
pub fn stopping()->bool{STOP.load(Ordering::Relaxed)}
pub fn sleep_cancelable(duration:Duration){
    let start=Instant::now();
    while !stopping(){let left=duration.saturating_sub(start.elapsed());if left.is_zero(){break;}thread::sleep(left.min(Duration::from_millis(100)));}
}
fn file_path()->io::Result<(PathBuf,File)>{
    let folder=if let Some(p)=std::env::var_os("PEARL_LOG_DIR"){PathBuf::from(p)}
        else if let Some(p)=std::env::var_os("LOCALAPPDATA"){PathBuf::from(p).join("Pearl-Ada").join("logs")}
        else{std::env::current_dir()?.join("logs")};
    fs::create_dir_all(&folder)?;
    let absolute=folder.canonicalize()?;
    let stamp=SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
    let name=format!("pearl-ada-{}-{:03}-{}.log",stamp.as_secs(),stamp.subsec_millis(),std::process::id());
    let path=absolute.join(name);
    let f=OpenOptions::new().write(true).create_new(true).open(&path)?;
    Ok((path,f))
}
fn write_loop(a:&Shared,file:File)->io::Result<()>{
    let mut out=BufWriter::with_capacity(256*1024,file);
    let mut last_flush=Instant::now();
    loop{
        let (rows,lost,closing)={
            let q=a.pending.lock().map_err(|_|io::Error::other("log queue"))?;
            let (mut q,_)=a.log_wake.wait_timeout_while(q,Duration::from_secs(1),|p|p.lines.is_empty()&&p.lost==0&&!p.closing)
                .map_err(|_|io::Error::other("log queue"))?;
            (std::mem::take(&mut q.lines),std::mem::take(&mut q.lost),q.closing)
        };
        for line in rows{writeln!(out,"{line}")?;}
        if lost!=0{writeln!(out,"[ADA_LOG_OVERFLOW] dropped={lost}")?;}
        if closing||last_flush.elapsed()>=Duration::from_secs(1){out.flush()?;last_flush=Instant::now();}
        if closing{return Ok(());}
    }
}
fn readings_text(r:Option<Readings>)->(String,String){
    let r=r.filter(|x|x.when.elapsed()<=SENSOR_FRESH);
    (r.and_then(|x|x.power_mw).map(|x|format!("{:.1} W",f64::from(x)/1000.0)).unwrap_or_else(||"--".into()),
     r.and_then(|x|x.temp_c).map(|x|format!("{x} °C")).unwrap_or_else(||"--".into()))
}
fn status_loop(a:&Shared,macs:u64){
    let mut start=Instant::now();
    let mut last=0;
    let mut warned=false;
    loop{
        let Ok(status)=a.status.lock() else{return};
        let Ok((status,_))=a.status_wake.wait_timeout_while(status,INTERVAL,|s|!s.closing) else{return};
        if status.closing{return;}
        let (phase,c,r)=(status.phase,status.counts,status.sensor);
        drop(status);
        let now=Instant::now();
        let delta=c.groups.saturating_sub(last);
        let rate=delta as f64*macs as f64/1e12/now.duration_since(start).as_secs_f64().max(0.001);
        let (p,t)=readings_text(r);
        println!("{} | {:.3} TMAC/s | GPU {} / {} | shares +{} / -{}",phase.text(),rate,p,t,c.accepted,c.rejected);
        if a.log_failed.load(Ordering::Relaxed)&&!warned{
            eprintln!("Diagnostic log could not be written.");warned=true;
        }
        start=now;last=c.groups;
    }
}
impl Console{
    pub fn open(gpu:u32,wallet:&str,password:&str,macs:u64)->io::Result<Self>{
        let (path,file)=file_path()?;
        let secrets=[wallet,password].into_iter().filter(|s|s.len()>=4).map(str::to_owned).collect();
        let a=Arc::new(Shared{
            pending:Mutex::new(Pending::default()),log_wake:Condvar::new(),log_failed:AtomicBool::new(false),
            status:Mutex::new(Status{phase:Phase::default(),counts:Counts::default(),sensor:None,closing:false}),
            status_wake:Condvar::new(),secrets,
        });
        UI.set(a.clone()).map_err(|_|io::Error::other("console already configured"))?;
        let (sender,written)=mpsc::sync_channel(1);
        let t=a.clone();
        thread::Builder::new().name("ada-log-writer".into()).spawn(move||{
            let ok=write_loop(&t,file).is_ok();
            t.log_failed.store(!ok,Ordering::Relaxed);
            let _=sender.send(ok);
        })?;
        let t=a.clone();
        let console_thread=thread::Builder::new().name("ada-status".into()).spawn(move||status_loop(&t,macs))?;
        let t=a.clone();
        // Sensor failures are independent of both mining and the status clock.
        let _=thread::Builder::new().name("ada-nvml".into()).spawn(move||{
            if let Some(mut gpu)=nv::Sensor::open(gpu){
                while !stopping(){
                    let (mw,c)=gpu.read();
                    if let Ok(mut s)=t.status.lock(){if s.closing{return;}s.sensor=Some(Readings{power_mw:mw,temp_c:c,when:Instant::now()});}
                    else{return;}
                    sleep_cancelable(SENSOR_INTERVAL);
                }
            }else{detail(format_args!("[ADA_SENSOR] NVML or exact PCI mapping unavailable; power/temperature not reported"));}
        });
        if !nv::install_interrupt(){detail(format_args!("[ADA_CONTROL] Windows console stop handler unavailable"));}
        let saved=display_path(&path);
        println!("Starting. Log: {saved}");
        detail(format_args!("[ADA_HOST] revision=1.1.0 summary_interval_s=1 sensor_interval_s=1 gpu_ordinal={gpu}"));
        Ok(Self{a,written,console_thread:Some(console_thread),started:Instant::now()})
    }
    pub fn finish(mut self,ok:bool,macs:u64){
        STOP.store(true,Ordering::Relaxed);
        let end=self.a.status.lock().map(|mut s|{
            s.closing=true;
            let result=(s.counts,s.sensor);
            self.a.status_wake.notify_one();result
        }).ok();
        if let Some(j)=self.console_thread.take(){let _=j.join();}
        let (c,r)=end.unwrap_or((Counts::default(),None));
        let total_s=self.started.elapsed().as_secs_f64().max(0.001);
        let rate=c.groups as f64*macs as f64/1e12/total_s;
        let (p,t)=readings_text(r);
        detail(format_args!("[ADA_EXIT] ok={} wall_s={total_s:.3} whole_run_TMAC_s={rate:.6} accepted={} rejected={}",u8::from(ok),c.accepted,c.rejected));
        if let Ok(mut q)=self.a.pending.lock(){q.closing=true;self.a.log_wake.notify_one();}
        let complete=self.written.recv_timeout(Duration::from_secs(3)).unwrap_or(false);
        println!("{} | {:.3} TMAC/s total | GPU {} / {} | shares +{} / -{}",if ok{"Stopped"}else{"Stopped with an error; see log"},rate,p,t,c.accepted,c.rejected);
        if !complete{eprintln!("Diagnostic log could not be fully flushed.");}
    }
}
fn display_path(p:&Path)->String{
    let s=p.to_string_lossy();
    if let Some(stripped)=s.strip_prefix(r"\\?\UNC\"){return format!(r"\\{stripped}");}
    s.strip_prefix(r"\\?\").unwrap_or(&s).to_owned()
}

#[cfg(windows)]
mod nv{
    use super::*;
    use std::{ffi::{c_char,c_int,c_uint,c_void},path::PathBuf};

    type Handle=*mut c_void;
    const SYSTEM32:u32=0x00000800;
    const DLL_LOAD_DIR:u32=0x00000100;
    #[link(name="kernel32")]
    unsafe extern "system"{
        fn LoadLibraryExW(name:*const u16,file:Handle,flags:u32)->Handle;
        fn GetProcAddress(module:Handle,name:*const c_char)->Handle;
        fn FreeLibrary(module:Handle)->i32;
        fn SetConsoleCtrlHandler(callback:Option<unsafe extern "system" fn(u32)->i32>,add:i32)->i32;
    }
    unsafe extern "system" fn control(event:u32)->i32{
        match event{
            0|1|2|5|6=>{STOP.store(true,Ordering::Relaxed);1}
            _=>0,
        }
    }
    pub fn install_interrupt()->bool{unsafe{SetConsoleCtrlHandler(Some(control),1)!=0}}
    struct Dll(Handle);
    impl Dll{
        fn load(name:&str,flags:u32)->Option<Self>{
            let w:Vec<_>=name.encode_utf16().chain([0]).collect();
            let h=unsafe{LoadLibraryExW(w.as_ptr(),std::ptr::null_mut(),flags)};
            (!h.is_null()).then_some(Self(h))
        }
        fn symbol(&self,name:&[u8])->Option<Handle>{
            let f=unsafe{GetProcAddress(self.0,name.as_ptr().cast())};
            (!f.is_null()).then_some(f)
        }
    }
    impl Drop for Dll{fn drop(&mut self){if !self.0.is_null(){unsafe{FreeLibrary(self.0);}}}}
    type CuInit=unsafe extern "system" fn(c_uint)->c_int;
    type CuGet=unsafe extern "system" fn(*mut c_int,c_int)->c_int;
    type CuPci=unsafe extern "system" fn(*mut c_char,c_int,c_int)->c_int;
    type NvInit=unsafe extern "C" fn()->c_int;
    type NvShutdown=unsafe extern "C" fn()->c_int;
    type NvPci=unsafe extern "C" fn(*const c_char,*mut Handle)->c_int;
    type NvPower=unsafe extern "C" fn(Handle,*mut c_uint)->c_int;
    type NvTemp=unsafe extern "C" fn(Handle,c_uint,*mut c_uint)->c_int;
    pub struct Sensor{_module:Dll,device:Handle,shutdown:NvShutdown,power:Option<NvPower>,temp:Option<NvTemp>}
    impl Sensor{
        pub fn open(ordinal:u32)->Option<Self>{
            let cuda=Dll::load("nvcuda.dll",SYSTEM32)?;
            let driver_init:CuInit=unsafe{std::mem::transmute(cuda.symbol(b"cuInit\0")?)};
            let device_get:CuGet=unsafe{std::mem::transmute(cuda.symbol(b"cuDeviceGet\0")?)};
            let get_pci:CuPci=unsafe{std::mem::transmute(cuda.symbol(b"cuDeviceGetPCIBusId\0")?)};
            let mut bus=[0i8;32];
            let mut cu_device=0;
            if unsafe{driver_init(0)}!=0||unsafe{device_get(&mut cu_device,ordinal as c_int)}!=0||
                unsafe{get_pci(bus.as_mut_ptr(),bus.len() as c_int,cu_device)}!=0||bus[0]==0||!bus.contains(&0){
                return None;
            }
            let module=Dll::load("nvml.dll",SYSTEM32).or_else(||{
                let base=std::env::var_os("ProgramW6432").map(PathBuf::from)?;
                let path=base.join("NVIDIA Corporation").join("NVSMI").join("nvml.dll");
                if !path.is_absolute(){return None;}
                Dll::load(path.to_str()?,DLL_LOAD_DIR|SYSTEM32)
            })?;
            let init:NvInit=unsafe{std::mem::transmute(module.symbol(b"nvmlInit_v2\0")?)};
            let shutdown:NvShutdown=unsafe{std::mem::transmute(module.symbol(b"nvmlShutdown\0")?)};
            let pci:NvPci=unsafe{std::mem::transmute(module.symbol(b"nvmlDeviceGetHandleByPciBusId_v2\0")?)};
            if unsafe{init()}!=0{return None;}
            let mut device=std::ptr::null_mut();
            if unsafe{pci(bus.as_ptr(),&mut device)}!=0||device.is_null(){
                unsafe{shutdown();}return None;
            }
            let power=module.symbol(b"nvmlDeviceGetPowerUsage\0").map(|x|unsafe{std::mem::transmute::<Handle,NvPower>(x)});
            let temp=module.symbol(b"nvmlDeviceGetTemperature\0").map(|x|unsafe{std::mem::transmute::<Handle,NvTemp>(x)});
            detail(format_args!("[ADA_SENSOR] physical_gpu_mapped_by_cuda_pci ordinal={ordinal}"));
            Some(Self{_module:module,device,shutdown,power,temp})
        }
        pub fn read(&mut self)->(Option<u32>,Option<u32>){
            let mut mw=0;
            let p=self.power.and_then(|f|(unsafe{f(self.device,&mut mw)}==0&&mw>0).then_some(mw));
            let mut c=0;
            let t=self.temp.and_then(|f|(unsafe{f(self.device,0,&mut c)}==0&&c<=150).then_some(c));
            (p,t)
        }
    }
    impl Drop for Sensor{fn drop(&mut self){unsafe{(self.shutdown)();}}}
}
#[cfg(not(windows))]
mod nv{
    pub struct Sensor;
    impl Sensor{
        pub fn open(_:u32)->Option<Self>{None}
        pub fn read(&mut self)->(Option<u32>,Option<u32>){(None,None)}
    }
    pub fn install_interrupt()->bool{false}
}

#[cfg(test)]
mod tests{
    use super::*;
    #[test]
    fn summary_cadence_and_stale_sensors(){
        assert_eq!(INTERVAL,Duration::from_secs(1));
        assert_eq!(SENSOR_INTERVAL,Duration::from_secs(1));
        let old=Readings{power_mw:Some(156300),temp_c:Some(71),when:Instant::now()-SENSOR_FRESH-Duration::from_millis(1)};
        assert_eq!(readings_text(Some(old)),("--".into(),"--".into()));
    }
    #[test]
    fn missing_sensor_is_not_zero(){assert_eq!(readings_text(None),("--".into(),"--".into()));}
    #[test]
    fn sensors_keep_independent_errors(){
        let r=Readings{power_mw:Some(143250),temp_c:None,when:Instant::now()};
        assert_eq!(readings_text(Some(r)),("143.2 W".into(),"--".into()));
    }
    #[test]
    fn logs_remove_secrets_and_preserve_line_boundaries(){
        assert_eq!(sanitize("tag wallet1234\r\nsuffix",&["wallet1234".into()]),"tag [redacted]  suffix");
        assert_eq!(sanitize("packet plain_proof deadbeef",&[]),"[SENSITIVE_LINE_SUPPRESSED]");
        assert_eq!(sanitize("packet Bearer abcdef",&[]),"[SENSITIVE_LINE_SUPPRESSED]");
    }
    #[test]
    fn writer_flushes_last_lines_and_reports_overflow_on_close(){
        let path=std::env::temp_dir().join(format!("ada-writer-test-{}-{}.log",std::process::id(),
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()));
        let f=OpenOptions::new().create_new(true).write(true).open(&path).unwrap();
        let a=Shared{
            pending:Mutex::new(Pending{lines:VecDeque::from(["[ADA_GROUP] sample".into(),"[CUDA] stderr".into()]),lost:3,closing:true}),
            log_wake:Condvar::new(),log_failed:AtomicBool::new(false),
            status:Mutex::new(Status{phase:Phase::default(),counts:Counts::default(),sensor:None,closing:false}),
            status_wake:Condvar::new(),secrets:Vec::new(),
        };
        write_loop(&a,f).unwrap();
        let content=fs::read_to_string(&path).unwrap();
        fs::remove_file(path).unwrap();
        assert_eq!(content.lines().collect::<Vec<_>>(),["[ADA_GROUP] sample","[CUDA] stderr","[ADA_LOG_OVERFLOW] dropped=3"]);
    }
    #[test]
    fn display_strips_verbatim_prefix_without_altering_unc(){
        assert_eq!(display_path(Path::new(r"\\?\C:\logs\ada.log")),r"C:\logs\ada.log");
        assert_eq!(display_path(Path::new(r"\\?\UNC\host\share\ada.log")),r"\\host\share\ada.log");
    }
}
