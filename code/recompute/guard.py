"""Linux 离线边界。先限内核读写与套接字，所有后代继承，再以 Python audit 记录访问。"""
import ctypes as C
import errno
import json
import os
from pathlib import Path
import platform
import re
import sys
from catalog import CODE, REPO, PACKAGE, PROJECT, RUNS, directory, regular, registry, put, area_name, area_path

DEFAULT_R=os.environ.get('IDIOLECTS_RSCRIPT','/home/user/.local/share/machine-idiolects/r-env/bin/Rscript')
DEVS=['/dev/null','/dev/zero','/dev/urandom','/dev/random','/dev/full','/dev/tty']
RUNTIME=['/usr','/etc','/sys','/proc/self','/proc/thread-self','/proc/cpuinfo','/proc/meminfo',
         '/proc/version','/proc/stat','/proc/loadavg','/proc/filesystems','/proc/swaps',
         '/proc/sys/kernel','/proc/sys/vm','/proc/sys/fs','/proc/uptime','/proc/diskstats']
libc=C.CDLL(None,use_errno=True)
# 在 WSL 的 9p 盘保留路径句柄至所有子进程结束，避免内核回收规则绑定的 inode。
_pins=[]

def success(result,label):
    if result<0:
        n=C.get_errno()
        raise OSError(n,label+' '+os.strerror(n))
    return result

def runpath(name):
    if not isinstance(name,str) or not re.fullmatch(r'[\w-][\w.-]{0,90}',name) or name.endswith('.'):
        raise ValueError('批次名须为单个新目录名')
    assert directory(RUNS)==RUNS
    path=RUNS/name
    assert path.resolve()==path and not path.is_symlink()
    return path

def configure(batch,rscript):
    assert batch==runpath(batch.name)
    # 禁止继承联网端点、模型覆盖、用户软件路径或原运行标识。
    r=Path(rscript).absolute()
    assert r.name=='Rscript' and r.is_file() and r.is_absolute()
    venv=Path(sys.prefix).resolve()
    r_root=r.resolve().parents[1]
    assert (r_root/'lib/R').is_dir() and (venv/'pyvenv.cfg').is_file()
    for path in (venv,r_root):
        assert path not in (Path('/'),Path('/home'),Path.home())
        assert all(not root.is_relative_to(path) and not path.is_relative_to(root)
                   for root in (PACKAGE,REPO))
        assert '.git' not in path.parts and 'alfworld' not in path.parts
    env=dict(LANG='C.UTF-8',LC_ALL='C.UTF-8',TZ='Asia/Shanghai',
             PATH=f'{r.parent}:{venv}/bin:/usr/bin:/bin',RELEASE_RSCRIPT=str(r),
             RELEASE_NAME=batch.name,RECONCILE_RUN=batch.name,PYTHONHASHSEED='0',
             PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',HOME=str(batch/'home'),
             XDG_CACHE_HOME=str(batch/'cache'),TMPDIR=str(batch),TMP=str(batch),TEMP=str(batch),
             OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
             R_DATATABLE_NUM_THREADS='1',RAYON_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',
             HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',
             TRANSFORMERS_OFFLINE='1',CUDA_VISIBLE_DEVICES='',USE_TORCH='0',USE_TF='0',USE_FLAX='0',
             GIT_OPTIONAL_LOCKS='0',RECONCILE_CORES='8',IDIOLECTS_DATA_ROOT=str(PACKAGE))
    os.environ.clear()
    os.environ.update(env)
    return r_root,venv

def forbid_network():
    # 不启动代理或网络命名空间。以不可卸载的 seccomp 过滤器拒绝网络调用。
    sec=C.CDLL('libseccomp.so.2',use_errno=True)
    sec.seccomp_init.argtypes=[C.c_uint32]
    sec.seccomp_init.restype=C.c_void_p
    sec.seccomp_syscall_resolve_name.argtypes=[C.c_char_p]
    sec.seccomp_rule_add.argtypes=[C.c_void_p,C.c_uint32,C.c_int,C.c_uint]
    sec.seccomp_load.argtypes=[C.c_void_p]
    sec.seccomp_release.argtypes=[C.c_void_p]
    ctx=sec.seccomp_init(0x7fff0000)
    if not ctx:
        raise RuntimeError('seccomp_init 失败')
    # socketpair 仅供本机父子进程间通信，不连接任何主机。
    denied='socket connect bind listen accept accept4 sendto sendmsg sendmmsg io_uring_setup'.split()
    try:
        for name in denied:
            nr=sec.seccomp_syscall_resolve_name(name.encode())
            if nr<0 or sec.seccomp_rule_add(ctx,0x00050000|errno.EPERM,nr,0)!=0:
                raise RuntimeError('禁网规则安装失败 '+name)
        if sec.seccomp_load(ctx)!=0:
            raise RuntimeError('当前内核无法加载批次禁网规则')
    finally:
        sec.seccomp_release(ctx)
    # 仅探测内核能否创建未连接的套接字，绝不发起连接。
    fd=libc.socket(2,1,0)
    if fd>=0:
        os.close(fd)
        raise RuntimeError('禁网自检失败')
    assert C.get_errno()==errno.EPERM
    return denied

def restrict(batch, r_env, venv, *, receipts=()):
    if platform.system()!='Linux' or platform.machine() not in ('x86_64','aarch64'):
        raise RuntimeError('需要支持 Landlock 的 Linux 环境')
    abi=success(libc.syscall(444,0,0,1),'Landlock ABI')
    assert abi>=3
    success(libc.prctl(38,1,0,0,0),'no_new_privs')
    blocked=forbid_network()
    # 限制读、写、执行、遍历、改名、建删与截断。冻结实物逐路径授权 READ_FILE。
    execute,write,read,listing=1,2,4,8
    mask=(1<<15)-1
    class Rule(C.Structure):
        _pack_=1
        _fields_=[('allowed_access',C.c_uint64),('parent_fd',C.c_int)]
    rights=C.c_uint64(mask)
    rs=success(libc.syscall(444,C.byref(rights),C.sizeof(rights),0),'landlock_create_ruleset')
    def allow(path,access):
        fd=os.open(path,os.O_PATH|os.O_CLOEXEC)
        try:
            rule=Rule(access,fd)
            success(libc.syscall(445,rs,1,C.byref(rule),0),'Landlock '+str(path))
        finally:
            _pins.append(fd)
    os.chdir(batch)
    data=registry()
    # 两个根只授权列目录。文件内容须按旧指纹和执行版登记逐件放行。
    for root in (PACKAGE,REPO):
        allow(root,listing)
    for p in data.registered.values():
        regular(p)
        allow(p,read)
    allow(batch,mask)
    # 唯一附加只读通道供验收工具比对已经落盘的批次。复算入口永远不传 receipts。
    for old in receipts:
        assert old!=batch and old==runpath(old.name) and directory(old)==old
        allow(old,read|listing)
    libs=set()
    for path in [*RUNTIME,*DEVS,r_env,venv]:
        p=Path(path)
        if p.exists():
            access=read|(execute|listing if p.is_dir() else 0)
            if path=='/dev/null':access|=write|(1<<14)
            allow(p,access)
            libs.add(str(p))
    success(libc.syscall(446,rs,0),'landlock_restrict_self')
    os.close(rs)
    info=dict(landlock_abi=abi,seccomp_deny=blocked,socket_probe='EPERM',manifest_sha256=data.digest,
              readable_files=len(data.registered),read_runtime=sorted(libs),inherited_by='全部子进程，含 R、SQLite 和补充包',
              roots={'03':str(PACKAGE),'04':str(REPO)},layout_sha256=data.layout,
              writable=area_name(batch),restricted=True,comparison_only=[v.name for v in receipts])
    put(batch/'隔离.json',info)
    return info

def observe(batch,label,*,receipts=()):
    # 在子进程执行任何项目模块前安装。记录请求，拒绝访问其他工作区、旧 ALF 和隐藏版本库。
    logfile=batch/'访问'/f'{label}.{os.getpid()}.jsonl'
    log=logfile.open('x',encoding='utf-8',buffering=1)
    seen=set()
    roots=(str(PACKAGE)+'/',str(REPO)+'/')
    scope=str(batch)+'/'
    readers=tuple(str(v)+'/' for v in receipts)
    libs=tuple(x+'/' for x in ('/usr','/lib','/lib64','/bin','/etc','/proc','/sys','/dev',sys.prefix,
                                 str(Path(os.environ['RELEASE_RSCRIPT']).resolve().parents[1])))
    def event(kind,target):
        key=(kind,target)
        if key not in seen:
            seen.add(key)
            log.write(json.dumps([kind,target],ensure_ascii=False)+'\n')
    def check(value,write=False,mode='open',dfd=None):
        if isinstance(value,int) or not isinstance(value,(str,bytes,os.PathLike)):
            return
        p=os.fsdecode(value)
        if dfd is not None and dfd>=0 and not os.path.isabs(p):
            p=os.path.join(os.readlink('/proc/self/fd/'+str(dfd)),p)
        p=os.path.abspath(p)
        if p.startswith(scope) or p==str(batch):
            kind='批次写' if write else '批次读'
            p=area_name(Path(p))
        elif not write and (p.startswith(readers) or p+'/' in readers):
            kind='验收只读批次'
            p=area_name(Path(p))
        elif p=='/dev/null':
            kind='运行环境'
        elif not write and (p.startswith(roots) or p+'/' in roots):
            kind='包内读'
            p=area_name(Path(p))
            if p=='03/acceptance' or p.startswith('03/acceptance/') or '.git' in p.split('/'):
                event('拒绝',p)
                raise PermissionError('拒绝访问 '+p)
        elif not write and (p.startswith(libs) or p+'/' in libs):
            kind='运行环境'
        else:
            event('拒绝',p)
            raise PermissionError('访问不在授权范围 '+p)
        event(kind,mode+' '+p)
    def hook(action,a):
        if action in {'socket.connect','socket.sendto','socket.getaddrinfo','socket.bind','socket.gethostbyname','socket.gethostbyaddr'}:
            event('联网拒绝',action)
            raise PermissionError('禁网 '+action)
        if action=='open':
            check(a[0],bool(a[2] & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)))
        elif action in ('os.listdir','os.scandir'):
            check(a[0],mode=action)
        elif action=='sqlite3.connect' and str(a[0])!=':memory:':
            from urllib.parse import unquote
            check(unquote(str(a[0]).removeprefix('file:').split('?',1)[0]),mode='sqlite')
        elif action=='subprocess.Popen':
            exe=os.fsdecode(a[0])
            event('子进程',exe+' '+str(a[1])[:500])
            if Path(exe).name in {'ssh','git','rsync','curl','wget','scp','sftp'}:
                event('拒绝',exe)
                raise PermissionError(exe)
        elif action in ('os.rename','os.link'):
            check(a[0],True,action,a[2])
            check(a[1],True,action,a[3])
        elif action=='os.symlink':
            raise PermissionError('禁止建立符号链接')
        elif action in ('os.remove','os.rmdir','os.mkdir'):
            check(a[0],True,action,a[-1])
    event('启动',label)
    sys.addaudithook(hook)

def summarize(batch):
    from collections import Counter
    import csv
    count=Counter()
    outside=[]
    registered=set(registry().registered)
    procs=[]
    opened=set()
    for log in sorted((batch/'访问').iterdir()):
        assert log.suffix=='.jsonl'
        with log.open(encoding='utf-8') as f:
            for line in f:
                kind,value=json.loads(line)
                count[kind]+=1
                if kind=='启动':procs.append(value)
                if kind in ('拒绝','联网拒绝'):
                    outside.append([log.name,kind,value])
                if kind=='包内读':
                    action,_,path=value.partition(' ')
                    if action in ('open','sqlite'):
                        if path in registered:
                            opened.add(path)
                        elif area_path(path).is_file():
                            outside.append([log.name,'未登记实物',path])
    info=dict(observers=sorted(procs),events=dict(count),distinct_frozen_inputs=len(opened),
              exclusions=outside,network='seccomp + audit',native_read='Landlock 逐文件白名单')
    put(batch/'访问结论.json',info)
    if outside:
        raise RuntimeError('发现越界请求 '+str(outside[:5]))
    return info
