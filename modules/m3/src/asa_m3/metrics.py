"""Sequence PER and phone-level metrics."""

from __future__ import annotations


def align_sequence(reference: list[int], hypothesis: list[int]) -> list[tuple[int | None, int | None]]:
    rows, cols = len(reference), len(hypothesis)
    dp = [[0 for _ in range(cols + 1)] for _ in range(rows + 1)]
    back = [[None for _ in range(cols + 1)] for _ in range(rows + 1)]
    for i in range(1, rows + 1): dp[i][0] = i; back[i][0] = "delete"
    for j in range(1, cols + 1): dp[0][j] = j; back[0][j] = "insert"
    for i in range(1, rows + 1):
        for j in range(1, cols + 1):
            choices = [(dp[i-1][j-1]+int(reference[i-1] != hypothesis[j-1]), "match" if reference[i-1] == hypothesis[j-1] else "substitute"), (dp[i-1][j]+1,"delete"),(dp[i][j-1]+1,"insert")]
            dp[i][j], back[i][j] = min(choices, key=lambda x:x[0])
    alignment=[]; i,j=rows,cols
    while i or j:
        op=back[i][j]
        if op in ("match","substitute"): alignment.append((reference[i-1],hypothesis[j-1]));i-=1;j-=1
        elif op=="delete": alignment.append((reference[i-1],None));i-=1
        elif op=="insert": alignment.append((None,hypothesis[j-1]));j-=1
    return list(reversed(alignment))


def align_counts(reference: list[int], hypothesis: list[int]) -> tuple[int, int, int]:
    aligned=align_sequence(reference,hypothesis)
    return (sum(r is not None and h is not None and r!=h for r,h in aligned),sum(r is not None and h is None for r,h in aligned),sum(r is None and h is not None for r,h in aligned))


def phone_level_metrics(alignments: list[tuple[int | None, int | None]], phones: dict[int, str]) -> dict[str, object]:
    counts={i:{"tp":0,"fp":0,"fn":0,"support":0} for i in phones}; matrix={}
    for ref,hyp in alignments:
        ref_label=phones.get(ref,"<insertion>") if ref is not None else "<insertion>"
        hyp_label=phones.get(hyp,"<deletion>") if hyp is not None else "<deletion>"
        matrix.setdefault(ref_label,{}); matrix[ref_label][hyp_label]=matrix[ref_label].get(hyp_label,0)+1
        if ref is not None: counts.setdefault(ref,{"tp":0,"fp":0,"fn":0,"support":0})["support"]+=1
        if ref is not None and ref==hyp: counts[ref]["tp"]+=1
        else:
            if ref is not None: counts[ref]["fn"]+=1
            if hyp is not None: counts.setdefault(hyp,{"tp":0,"fp":0,"fn":0,"support":0})["fp"]+=1
    result={}; f1s=[]
    for pid,c in counts.items():
        p=c["tp"]/max(1,c["tp"]+c["fp"]);r=c["tp"]/max(1,c["tp"]+c["fn"]);f=2*p*r/max(1e-12,p+r)
        if c["support"]: f1s.append(f)
        result[phones.get(pid,str(pid))]={**c,"precision":p,"recall":r,"f1":f}
    return {"per_phone":result,"confusion_matrix":matrix,"macro_f1_observed_reference_phones":sum(f1s)/len(f1s) if f1s else 0.0,"macro_f1_phone_count":len(f1s),"alignment_rule":"Levenshtein minimum edit alignment; diagonal is match/substitution, reference-only is deletion (FN), hypothesis-only is insertion (FP); ties prefer diagonal, then deletion, then insertion."}


def phone_metrics(references: list[list[int]], hypotheses: list[list[int]], class_ids: list[int]) -> dict[str, object]:
    s = d = ins = 0
    for ref, hyp in zip(references, hypotheses, strict=True):
        cs, cd, ci = align_counts(ref, hyp)
        s += cs; d += cd; ins += ci
    n = sum(map(len, references))
    return {"substitutions": s, "deletions": d, "insertions": ins, "reference_phones": n, "per_percent": 100.0 * (s + d + ins) / max(1, n), "phone_level_metrics": "unavailable_without defensible token alignment; sequence PER is reported"}
