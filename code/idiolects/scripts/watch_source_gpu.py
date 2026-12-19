"""Move source sampling to the first idle >=40 GiB-class GPU after a real smoke test.

Credentials are read from the external file only. Existing requests remain in
their cache, and only this project's recorded server/controller can be stopped.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time

import requests
from remote import connect
from gpu_monitor import DEFAULT_MONITOR, direct_get, inventory, write_json

ROOT = Path(__file__).resolve().parents[1]
PROJECT = "/path/to/project"
PROJECT_ALIASES = (PROJECT, "/path/to/machine_idiolects_acl2027")
OPS = ROOT / "results/operations"


def remote(client, command):
    _, stdout, stderr = client.exec_command(command)
    output, error = stdout.read().decode(), stderr.read().decode()
    if stdout.channel.recv_exit_status() != 0:
        raise RuntimeError((error or output)[-2000:])
    return output


def stop_server(client, record):
    code = f"""import os,signal
from pathlib import Path
p=Path('/proc/{int(record['pid'])}/cmdline')
cmd=p.read_text() if p.exists() else ''
if any((a + '/') in cmd for a in {PROJECT_ALIASES!r}) and '--model' in cmd:
 if os.getpgid({int(record['pid'])}) == {int(record['pid'])}:
  os.killpg({int(record['pid'])},signal.SIGTERM)
"""
    remote(client, "/usr/bin/python3 -c " + shlex.quote(code))


def stop_controller():
    p = OPS / "source_controller.json"
    if not p.exists():
        return
    rec = json.loads(p.read_text())
    proc = Path('/proc') / str(rec['pid'])
    if proc.exists() and proc.joinpath('cwd').resolve() == ROOT:
        args = proc.joinpath('cmdline').read_bytes().split(b'\0')
        if b'scripts/run_source_phase.py' in args:
            os.kill(rec['pid'], signal.SIGTERM)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--info-file', required=True)
    ap.add_argument('--monitor', default=DEFAULT_MONITOR)
    ap.add_argument('--snapshot', type=Path)
    ap.add_argument('--poll-seconds', type=float, default=5)
    args = ap.parse_args()
    OPS.mkdir(exist_ok=True, parents=True)
    lock = (OPS / 'source_gpu_watch.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    statefile = OPS / 'source_gpu_watch.json'
    if statefile.exists() and json.loads(statefile.read_text()).get('migrated'):
        raise SystemExit('Source migration already recorded; inspect before starting another watcher')
    cooldown = {}
    while True:
        try:
            maintenance = OPS / 'source_maintenance.json'
            if maintenance.exists() and json.loads(maintenance.read_text()).get('until', 0) > time.time():
                write_json(statefile, dict(pid=os.getpid(), migrated=False, phase='maintenance', checked_at=time.time()))
                time.sleep(args.poll_seconds)
                continue
            snapshot = inventory(args.monitor, args.snapshot)
            candidates = [(s, g) for s in snapshot['servers'] for g in s.get('gpus', [])
                          if int(g['memory_total']) >= 40000 and int(g['memory_used']) < 128
                          and int(g['utilization_gpu']) < 5 and cooldown.get((s['port'],g['index']),0) < time.time()]
            write_json(statefile, dict(pid=os.getpid(), migrated=False, phase='watching', checked_at=time.time(), idle_large_gpus=len(candidates), poll_seconds=args.poll_seconds))
            if not candidates:
                time.sleep(args.poll_seconds)
                continue
            server, gpu = candidates[0]
            assert str(gpu['index']).isdigit()
            print('Idle candidate',server['name'],'GPU',gpu['index'],flush=True)
            write_json(statefile, dict(pid=os.getpid(), migrated=False, phase='deploying', checked_at=time.time(),
                                      claim=dict(port=server['port'], index=gpu['index']), poll_seconds=args.poll_seconds))
            client = connect(args.info_file, int(server['port']))
            record, tunnel = None, None
            try:
                # Account for the container's RAM limit, not the host's physical RAM.
                check = "from pathlib import Path; p=Path('/sys/fs/cgroup'); m=(p/'memory.max').read_text().strip(); c=int((p/'memory.current').read_text()); s=dict(x.split() for x in (p/'memory.stat').read_text().splitlines()); free=int(m)-c+int(s.get('inactive_file',0)) if m!='max' else 999*1024**3; assert free>12*1024**3, 'Less than 12 GiB available container RAM'"
                remote(client, '/usr/bin/python3 -c ' + shlex.quote(check))
                sftp=client.open_sftp()
                sftp.put(str(ROOT/'scripts/launch_server.py'), PROJECT+'/operations/launch_server.py')
                sftp.put(str(ROOT/'configs/models.yaml'), PROJECT+'/operations/models.yaml')
                sftp.close()
                cmd=[PROJECT+'/runtime/bin/python',PROJECT+'/operations/launch_server.py','S','--project',PROJECT,
                     '--roster',PROJECT+'/operations/models.yaml','--gpus',str(gpu['index']),'--port','18110',
                     '--dtype','half','--memory','0.85','--max-num-seqs','8','--max-num-batched-tokens','1024']
                record=json.loads(remote(client,shlex.join(cmd)))
                (OPS/'server_S_large.json').write_text(json.dumps(dict(ssh_port=server['port'],**record),indent=2))
                log=(OPS/'source_large_tunnel.log').open('a')
                tunnel=subprocess.Popen([sys.executable,'scripts/tunnel.py','--info-file',args.info_file,
                                         '--port',str(server['port']),'--local','18110','--remote','18110'],
                                        cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                deadline=time.monotonic()+900
                while time.monotonic()<deadline:
                    try:
                        if direct_get('http://127.0.0.1:18110/health',timeout=5).status_code==200:
                            break
                    except requests.RequestException:
                        pass
                    time.sleep(10)
                else:
                    raise RuntimeError('Large-GPU source server did not become healthy')
                runtime_path=OPS/'model_runtime.json'
                runtime=json.loads(runtime_path.read_text())
                runtime['S'].update(base_url='http://127.0.0.1:18110/v1',execution_id='vllm-0.10.2_torch-2.8.0_fp16_single_seed13')
                candidate=OPS/'source_candidate_runtime.json';candidate.write_text(json.dumps(runtime,indent=2))
                env=dict(os.environ,IDIOLECTS_MODEL_RUNTIME=str(candidate))
                with (OPS/'e0_S_large.log').open('a') as log:
                    subprocess.run([sys.executable,'-m','idiolects.run','--exp','E0','--stage','pre','--model','S'],
                                   cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
                stop_controller()
                time.sleep(3)
                candidate.replace(runtime_path)
                env.update(IDIOLECTS_MODEL_RUNTIME=str(runtime_path),IDIOLECTS_SOURCE_WORKERS='8')
                with (OPS/'source_phase_large_gpu.log').open('a') as log:
                    worker=subprocess.Popen([sys.executable,'-u','scripts/run_source_phase.py'],cwd=ROOT,env=env,
                                            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                old=connect(args.info_file,22)
                try:
                    previous=json.loads(remote(old,'cat '+shlex.quote(PROJECT+'/operations/server_S_18010.json')))
                    stop_server(old,previous)
                finally:
                    old.close()
                write_json(statefile, dict(pid=os.getpid(), migrated=True, phase='migrated', checked_at=time.time(), source_controller_pid=worker.pid,
                                          ssh_port=server['port'],gpu=gpu,server=record))
                print('Source sampling migrated after fixed-prompt verification',flush=True)
                return
            except Exception as error:
                print('Candidate failed:',repr(error),flush=True)
                cooldown[(server['port'],gpu['index'])]=time.time()+600
                if record:
                    stop_server(client,record)
                if tunnel:
                    tunnel.terminate()
            finally:
                client.close()
        except Exception as error:
            print('Watcher retry:',repr(error),flush=True)
        time.sleep(args.poll_seconds)


if __name__=='__main__':
    main()
