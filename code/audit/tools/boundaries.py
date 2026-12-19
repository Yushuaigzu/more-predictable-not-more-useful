"""仅为本阶段的本机验证进程限制写入，不修改系统或源文件。"""
import os,ctypes,sys
from pathlib import Path
def confine(folder):
    folder=Path(folder).resolve(strict=True)
    assert folder.is_relative_to(Path(__file__).resolve().parents[1])
    libc=ctypes.CDLL(None,use_errno=True)
    def success(r):
        if r<0:raise OSError(ctypes.get_errno(),os.strerror(ctypes.get_errno()))
        return r
    abi=success(libc.syscall(444,0,0,1))
    if abi<3:raise RuntimeError('需 Landlock ABI >=3')
    mask=sum(1<<b for b in [1,*range(4,15)])
    class Rule(ctypes.Structure):
        _pack_=1
        _fields_=[('allowed_access',ctypes.c_uint64),('parent_fd',ctypes.c_int)]
    fs=ctypes.c_uint64(mask)
    ruleset=success(libc.syscall(444,ctypes.byref(fs),ctypes.sizeof(fs),0))
    for p,access in [(folder,mask),('/dev/null',2|(1<<14))]:
        fd=os.open(p,os.O_PATH|os.O_CLOEXEC)
        r=Rule(access,fd)
        success(libc.syscall(445,ruleset,1,ctypes.byref(r),0))
        os.close(fd)
    success(libc.prctl(38,1,0,0,0))
    success(libc.syscall(446,ruleset,0))
    os.close(ruleset)
    return abi
