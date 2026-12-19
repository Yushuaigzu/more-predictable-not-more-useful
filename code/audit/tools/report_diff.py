"""以相同数值在内存生成两版 RESULTS.md，核对已封存的报告散列。"""
from version_compare import *
from manuscript import report
class InMemory:
    def write_text(self,s,encoding='utf8'):
        self.data=s.encode(encoding)
def build(module):
    out=InMemory()
    get=lambda name:json.loads((P/name).read_text())
    proof=get('verification.json')
    module.write_report(out,get('analysis.json'),get('mixed.json'),proof['checks'],proof['replay'])
    return dict(sha256=checksum(out.data),size=len(out.data),matches=out.data==(P/'RESULTS.md').read_bytes())
def main():
    data=dict(current=build(report),HEAD=build(memory('old_report',head('report'))))
    assert data['current']['matches'] and not data['HEAD']['matches']
    print(json.dumps(data,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
