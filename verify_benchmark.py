from healthmon.research.study import *
from healthmon.research.commands import MODEL,BENCHMARK
world,policy,meta=load_model(MODEL)
report=json.loads(BENCHMARK.read_text())
assert meta==report['design']
for split,mode,shift in [('test','standard',False),('shifted','standard',True),('complex','compound',False),('novel','novel',True)]:
    pts=make_cohort(split,64,6893,shifted=shift,mode=mode)
    result=benchmark(pts,world,policy)
    assert result==report['test'][split],split
    assert score_forecasts(pts,world)==report['forecasts'][split]
    assert score_understanding(pts,world)==report['understanding'][split]
    print(split,'verified',flush=True)
