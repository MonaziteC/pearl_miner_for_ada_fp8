// SPDX-License-Identifier: ISC
// One-click Windows launcher. No shell, Python, PowerShell or admin required.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <commdlg.h>
#include <filesystem>
#include <string>
#include <vector>
#include <cstdio>
#include <stdexcept>
#include <algorithm>
#include <fstream>
namespace fs=std::filesystem;
struct Handle{
    HANDLE v=INVALID_HANDLE_VALUE;
    explicit Handle(HANDLE h=INVALID_HANDLE_VALUE):v(h){}
    ~Handle(){close();}
    void close(){if(v!=INVALID_HANDLE_VALUE&&v!=nullptr)CloseHandle(v);v=INVALID_HANDLE_VALUE;}
    Handle(const Handle&)=delete;Handle& operator=(const Handle&)=delete;
};
static void fail(const char* where){
    throw std::runtime_error(std::string(where)+" (Win32 error "+std::to_string(GetLastError())+")");
}
static void write_all(HANDLE h,const char* data,DWORD n){
    if(h==INVALID_HANDLE_VALUE||h==nullptr)return;
    while(n){DWORD done=0;if(!WriteFile(h,data,n,&done,nullptr)||!done)return;data+=done;n-=done;}
}
struct Log{
    Handle file;
    HANDLE screen=GetStdHandle(STD_OUTPUT_HANDLE);
    explicit Log(const fs::path& path):file(CreateFileW(path.c_str(),GENERIC_WRITE,FILE_SHARE_READ,nullptr,CREATE_NEW,FILE_ATTRIBUTE_NORMAL,nullptr)){
        if(file.v==INVALID_HANDLE_VALUE)fail("create log");
    }
    void bytes(const char* p,DWORD n){write_all(file.v,p,n);write_all(screen,p,n);}
    void line(const std::string& s){bytes(s.data(),DWORD(s.size()));bytes("\r\n",2);}
    void flush(){FlushFileBuffers(file.v);}
};
static std::wstring quote(const std::wstring& s){
    std::wstring r=L"\"";size_t slashes=0;
    for(wchar_t c:s){
        if(c==L'\\'){++slashes;continue;}
        if(c==L'"')r.append(slashes*2+1,L'\\');else r.append(slashes,L'\\');
        slashes=0;r+=c;
    }
    r.append(slashes*2,L'\\');r+=L'"';return r;
}
static DWORD run(Log& log,const fs::path& exe,const std::vector<std::wstring>& args){
    SECURITY_ATTRIBUTES sa{sizeof(sa),nullptr,TRUE};
    HANDLE read=nullptr,write=nullptr;
    if(!CreatePipe(&read,&write,&sa,0))fail("CreatePipe");
    Handle rd(read),wr(write);
    if(!SetHandleInformation(rd.v,HANDLE_FLAG_INHERIT,0))fail("SetHandleInformation");
    Handle input(CreateFileW(L"NUL",GENERIC_READ,FILE_SHARE_READ|FILE_SHARE_WRITE,&sa,OPEN_EXISTING,FILE_ATTRIBUTE_NORMAL,nullptr));
    if(input.v==INVALID_HANDLE_VALUE)fail("open NUL");
    STARTUPINFOW si{};si.cb=sizeof(si);si.dwFlags=STARTF_USESTDHANDLES;
    si.hStdInput=input.v;si.hStdOutput=wr.v;si.hStdError=wr.v;
    PROCESS_INFORMATION pi{};
    std::wstring cmd=quote(exe.wstring());for(const auto& a:args){cmd+=L" ";cmd+=quote(a);}
    std::vector<wchar_t> buf(cmd.begin(),cmd.end());buf.push_back(0);
    if(!CreateProcessW(exe.c_str(),buf.data(),nullptr,nullptr,TRUE,CREATE_NO_WINDOW,nullptr,nullptr,&si,&pi))fail("CreateProcess");
    Handle proc(pi.hProcess),thread(pi.hThread);wr.close();input.close();
    char block[8192];
    for(;;){DWORD n=0;if(!ReadFile(rd.v,block,sizeof(block),&n,nullptr)){if(GetLastError()==ERROR_BROKEN_PIPE)break;fail("read child output");}if(!n)break;log.bytes(block,n);}
    if(WaitForSingleObject(proc.v,INFINITE)!=WAIT_OBJECT_0)fail("wait child");
    DWORD code=1;if(!GetExitCodeProcess(proc.v,&code))fail("child exit code");
    log.line("[CHILD_EXIT] "+exe.filename().string()+" code="+std::to_string(code));log.flush();
    return code;
}

static void telemetry(Log& log,const char* phase){
    wchar_t sys[MAX_PATH];UINT n=GetSystemDirectoryW(sys,MAX_PATH);
    fs::path tool=n&&n<MAX_PATH?fs::path(sys)/L"nvidia-smi.exe":fs::path();
    if(!fs::is_regular_file(tool)){
        wchar_t pf[32768];DWORD k=GetEnvironmentVariableW(L"ProgramFiles",pf,32768);
        if(k&&k<32768)tool=fs::path(pf)/L"NVIDIA Corporation"/L"NVSMI"/L"nvidia-smi.exe";
    }
    log.line(std::string("[TELEMETRY] ")+phase+" (snapshot, not in-kernel telemetry)");
    if(!fs::is_regular_file(tool)){log.line("[TELEMETRY] nvidia-smi not found; optional");return;}
    try{run(log,tool,{L"--query-gpu=index,name,pstate,clocks.current.graphics,clocks.current.memory,temperature.gpu,power.draw,utilization.gpu,memory.used",L"--format=csv"});}
    catch(const std::exception& e){log.line(std::string("[TELEMETRY] unavailable: ")+e.what());}
}



struct ContinuousTelemetry26{
    Handle proc;fs::path path;
    explicit ContinuousTelemetry26(const fs::path& folder){
        wchar_t sys[MAX_PATH];UINT n=GetSystemDirectoryW(sys,MAX_PATH);
        fs::path exe=n&&n<MAX_PATH?fs::path(sys)/L"nvidia-smi.exe":fs::path();
        if(!fs::is_regular_file(exe)){wchar_t pf[32768];DWORD k=GetEnvironmentVariableW(L"ProgramFiles",pf,32768);if(k&&k<32768)exe=fs::path(pf)/L"NVIDIA Corporation"/L"NVSMI"/L"nvidia-smi.exe";}
        if(!fs::is_regular_file(exe))return;
        path=folder/"telemetry.csv";SECURITY_ATTRIBUTES sa{sizeof(sa),nullptr,TRUE};
        Handle output(CreateFileW(path.c_str(),GENERIC_WRITE,FILE_SHARE_READ,&sa,CREATE_NEW,FILE_ATTRIBUTE_NORMAL,nullptr));
        Handle input(CreateFileW(L"NUL",GENERIC_READ,FILE_SHARE_READ|FILE_SHARE_WRITE,&sa,OPEN_EXISTING,FILE_ATTRIBUTE_NORMAL,nullptr));
        if(output.v==INVALID_HANDLE_VALUE||input.v==INVALID_HANDLE_VALUE)return;
        std::wstring cmd=quote(exe.wstring())+L" --query-gpu=timestamp,index,pstate,clocks.current.graphics,clocks.current.memory,temperature.gpu,power.draw,utilization.gpu,memory.used --format=csv,noheader,nounits --loop-ms=250";
        std::vector<wchar_t> buf(cmd.begin(),cmd.end());buf.push_back(0);
        STARTUPINFOW si{};si.cb=sizeof(si);si.dwFlags=STARTF_USESTDHANDLES;si.hStdInput=input.v;si.hStdOutput=output.v;si.hStdError=output.v;
        PROCESS_INFORMATION pi{};if(CreateProcessW(exe.c_str(),buf.data(),nullptr,nullptr,TRUE,CREATE_NO_WINDOW,nullptr,nullptr,&si,&pi)){proc.v=pi.hProcess;CloseHandle(pi.hThread);}
    }
    void stop(){if(proc.v!=INVALID_HANDLE_VALUE){TerminateProcess(proc.v,0);WaitForSingleObject(proc.v,5000);proc.close();}}
    void append(Log& log){stop();log.line("[TELEMETRY26] timestamp,index,pstate,graphics_MHz,memory_MHz,temp_C,power_W,util_pct,mem_MiB (250ms samples)");
        std::ifstream f(path,std::ios::binary);std::string line;while(std::getline(f,line))log.line(line);log.line("[TELEMETRY26_END]");}
    ~ContinuousTelemetry26(){stop();}
};

static void preflight27(Log& log){
    // NVSMI query in a separate process with stdout captured in the log.
    // A sustained busy test is rejected by the user-visible gate below in Rust.
    log.line("[PREFLIGHT27] No clocks modified. Close other GPU workloads. Live test uses eight fresh jobs per batch. GPU kernels queued without per-job host fence.");
}
static fs::path node_config23(const fs::path& root){
    for(const auto& path: {root/L"regtest.conf",root.parent_path()/L"Pearl-Regtest"/L"regtest.conf",fs::path(L"D:\\Pearl-Regtest\\regtest.conf"),fs::path(L"C:\\Pearl-Regtest\\regtest.conf")})
        if(fs::is_regular_file(path))return fs::absolute(path);
    wchar_t path[32768]=L"regtest.conf";OPENFILENAMEW of{};of.lStructSize=sizeof(of);of.hwndOwner=GetConsoleWindow();
    of.lpstrFilter=L"Regtest configuration\0regtest.conf\0Config files\0*.conf\0All files\0*.*\0";
    of.lpstrFile=path;of.nMaxFile=32768;of.lpstrTitle=L"Select regtest.conf beside your running Pearl node";
    of.Flags=OFN_FILEMUSTEXIST|OFN_PATHMUSTEXIST|OFN_NOCHANGEDIR;
    if(!GetOpenFileNameW(&of))throw std::runtime_error("Regtest configuration not selected.");
    return fs::path(path);
}

static int execute(bool selftest){
    wchar_t module[32768];DWORD n=GetModuleFileNameW(nullptr,module,DWORD(sizeof(module)/sizeof(*module)));
    if(!n||n>=sizeof(module)/sizeof(*module))fail("GetModuleFileName");
    fs::path root=fs::path(std::wstring(module,n)).parent_path();
    if(!SetCurrentDirectoryW(root.c_str()))fail("SetCurrentDirectory");
    fs::create_directories("logs");
    SYSTEMTIME t{};GetLocalTime(&t);char stamp[96];
    std::snprintf(stamp,sizeof(stamp),"%04u%02u%02u-%02u%02u%02u-%03u-%lu",
        t.wYear,t.wMonth,t.wDay,t.wHour,t.wMinute,t.wSecond,t.wMilliseconds,(unsigned long)GetCurrentProcessId());
    fs::path folder=fs::path("logs")/stamp;
    if(!fs::create_directory(folder))throw std::runtime_error("run directory already exists");
    fs::path logfile=folder/"pearl-v4-test.log";
    Log log(logfile);
    bool ok=false;
    try{
        log.line("Pearl V4 Local Miner 0.41 - Ada native FP8 direct-h CRT3 and resident operand prepack");
        log.line("[RUN] "+std::string(stamp));
        log.line("[LOG] "+logfile.generic_string());
        if(!fs::is_regular_file("fp8-engine.exe")||!fs::is_regular_file("v4-official.exe")||
           !fs::is_regular_file("scan_job/params.bin")||!fs::is_regular_file("scan_job/samples.bin"))
            throw std::runtime_error("Package incomplete. Extract the ENTIRE zip before launching.");
        if(selftest){
            log.line("[STAGE] CPU package self-test (no GPU required)");
            ok=run(log,root/L"fp8-engine.exe",{L"--scan-cpu",L"scan_job"})==0;
        }else{
            auto cfg=node_config23(root);
            log.line("[STAGE] Start local TCP pool and both GPU workers, using live Regtest node.");
            preflight27(log);
            telemetry(log,"BEFORE_GPU");
            ContinuousTelemetry26 monitor(folder);
            DWORD status=run(log,root/L"v4-official.exe",{L"local-run",cfg.wstring(),folder.generic_wstring(),(root/L"fp8-engine.exe").wstring()});
            monitor.append(log);
            telemetry(log,"AFTER_GPU");
            ok=status==0;
        }
    }catch(const std::exception& e){log.line(std::string("[ERROR] ")+e.what());ok=false;}
    log.line(std::string("[FINAL] ")+(ok?"PASS":"FAIL"));
    log.line("Send this log for analysis: "+logfile.generic_string());log.flush();
    if(!selftest){
        std::wstring title=ok?L"Pearl V4 Test - PASS":L"Pearl V4 Test - FAIL";
        SetConsoleTitleW(title.c_str());
        std::wstring path=(root/logfile).wstring();
        // Open Explorer only after all tests finish; no shell script.
        // User can send the selected log, then close the console.
        std::wstring cmd=L"explorer.exe /select,"+quote(path);
        std::vector<wchar_t> b(cmd.begin(),cmd.end());b.push_back(0);
        STARTUPINFOW si{};si.cb=sizeof(si);PROCESS_INFORMATION pi{};
        if(CreateProcessW(nullptr,b.data(),nullptr,nullptr,FALSE,0,nullptr,nullptr,&si,&pi)){CloseHandle(pi.hThread);CloseHandle(pi.hProcess);}
        std::printf("\nPress Enter to close this window.\n");std::fflush(stdout);
        std::getchar();
    }
    return ok?0:1;
}
int wmain(int argc,wchar_t** argv){
    bool selftest=argc==2&&std::wstring(argv[1])==L"--self-test";
    SetConsoleTitleW(L"Pearl V4 Test");
    try{return execute(selftest);}
    catch(const std::exception& e){
        std::fprintf(stderr,"[FATAL] %s\n",e.what());
        if(!selftest){std::fprintf(stderr,"Press Enter to close.\n");std::getchar();}
        return 1;
    }
}
