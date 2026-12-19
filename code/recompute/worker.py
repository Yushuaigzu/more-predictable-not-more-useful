"""只由禁网主入口调用。每个 Python 子进程安装文件观察。"""
import os, sys, runpy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from guard import runpath,observe
from catalog import CODE,PROJECT,registry

def main():
    if not __debug__ or os.environ.get('OFFLINE_GUARDED')!='1':
        raise RuntimeError('请通过recompute.py 运行')
    batch=runpath(os.environ['RELEASE_NAME'])
    key=sys.argv[1]
    args=sys.argv[2:]
    label=key
    if key=='supplement':
        assert args[0] in ('classify.py','check.py','replay.py')
        script=Path.cwd()/args[0]
        assert script.parent.is_relative_to(batch) and script.resolve()==script
        label+='-'+script.stem
        args=args[1:]
        sys.path.insert(0,str(script.parent))
    elif key=='review_one':
        assert args[0].isidentifier()
        script=CODE/'review'/(args[0]+'.py')
        label+='-'+args[0]
        args=args[1:]
        sys.path.insert(0,str(script.parent))
    else:
        from recompute import groups
        assert key in groups+['report']
        script=CODE/(key+'.py')
        if args:
            assert key=='environment' and args[0]=='worker'
            label+='-ALF'
    observe(batch,label)
    if key!='supplement':
        registry().physical(script.relative_to(CODE.parent).as_posix())
    sys.argv=[str(script),*args]
    runpy.run_path(str(script),run_name='__main__')
if __name__=='__main__':main()
