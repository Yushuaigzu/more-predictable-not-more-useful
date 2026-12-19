from 服务器只读 import *
JOBS={'P1':'e10_det_P1_seq8','P2':'e10_det_P2_seq1','X1':'e16_r6_det_X1_seq1','X2':'e15_det_X2','X3':'e15_det_X3'}
def deployment():
    paths=[]
    for model,job in JOBS.items():
        status=json.loads(Path('idiolects/results/operations/idle_pool',job,'status.json').read_text())
        assert status['started_at']<=json.loads(Path('idiolects/results/E0',f'model_{model}_det.json').read_text())['time']<=status['finished_at']
        prefix='operations/idle_pool/'+job+'/attempt_'+str(status['attempt'])+'/'
        paths.extend(prefix+f for f in ['deployment.json','runtime.json'])
    pulls(paths,'复测部署')
if __name__=='__main__':deployment()
