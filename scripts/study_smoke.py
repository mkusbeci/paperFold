import time
from pathlib import Path
import paperfold.study as S

if __name__ == "__main__":
    S.OUT = Path("data/study_smoke")
    import shutil; shutil.rmtree(S.OUT, ignore_errors=True)
    st = S.Study(workers=3, hours=20)
    t = time.time()
    st.stage_A(per_family=(("classic", 2), ("lock", 3), ("wide", 3)))
    print("A", round(time.time() - t), "s", len(st.evals), "valid", sum(e["valid"] for e in st.evals))
    for e in st.evals: print(" ", e["family"], round(e["score"], 2), e.get("why", ""), round(e.get("seconds", 0)))
    st.stage_B(starts_per_family=1, iters=1, lam=2)
    st.stage_D(n=2)
    from paperfold.study_report import write_report
    print(write_report(st, make_video=False))
    st.pool.close() if st.pool else None
