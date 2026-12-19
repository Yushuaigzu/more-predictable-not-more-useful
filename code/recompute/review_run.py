"""重新执行独立审查链，产物和当前文档版本均在本批次确认。"""
from auditlib import *
import subprocess
def run():
    cmd=[sys.executable,'-I','-B','-u',str(CODE/'worker.py'),'review_one','recheck']
    subprocess.run(cmd,cwd=BATCHROOT,check=True)
    stamp=read(CALC/'审查/逐件核查.json')
    assert stamp['sources']==13 and stamp['changed']==4 and stamp['steps']==16
    save('review_run.json',stamp)
if __name__=='__main__':run()
