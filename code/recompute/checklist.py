"""从 code 根目录复查一个完整批次。重新遍读所有实物和归档成员，旧 F 与新 N 编号独立核对。"""
import sys,argparse
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
from attest import session

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('name',help='03 数据根的acceptance/ 下已经完成 all 或 report 的批次名')
    ap.add_argument('unit',nargs='*',help='可选，附加列出单元文件数，如 R01 R28。仍会执行全量校验。')
    ap.add_argument('--output',help='全新核查记录目录名，默认自动命名')
    a=ap.parse_args()
    with session('清单复查',[a.name],a.output,a.unit) as (dest,inputs,summary):
        if a.unit:
            for k,r in summary[a.name].items():print(k,r['selected'])
if __name__=='__main__':main()
