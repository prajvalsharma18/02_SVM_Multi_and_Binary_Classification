#!/usr/bin/env python3
"""Run only the Table 10 Wav2Vec2-Base L4 RBF-SVM LOSPCO condition."""
from __future__ import annotations

import csv
import json
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluation.lospco import read_csv, validate_lospco_manifests, SEVERITY_ORDER
from src.classification.svm_loso import train_variance_gamma

OUT = ROOT / "results/paper_reproduction/table10_l4_wav2vec2_svm_all_blocks_all_mics"
MICS = tuple(f"M{i}" for i in range(2, 9))
ELIGIBLE = {"F03", "M04", "M12", "F02", "M07", "M16", "F04", "M05", "M11", "F05", "M08", "M10"}
ROSTER_SEVERITY = {"F03":"Very Low", "M04":"Very Low", "M12":"Very Low", "F02":"Low", "M07":"Low", "M16":"Low", "F04":"Medium", "M05":"Medium", "M11":"Medium", "F05":"High", "M08":"High", "M10":"High"}
LABELS = list(SEVERITY_ORDER)

def save_csv(path, rows, fields=None):
    if fields is None: fields = list(rows[0]) if rows else []
    with path.open("x", newline="", encoding="utf-8") as f:
        w=csv.DictWriter(f, fieldnames=fields, extrasaction="ignore"); w.writeheader(); w.writerows(rows)

def metric_rows(y, pred):
    cm=confusion_matrix(y,pred,labels=LABELS)
    return cm, float(accuracy_score(y,pred)), float(f1_score(y,pred,labels=LABELS,average="macro",zero_division=0))

def main():
    if OUT.exists(): raise FileExistsError(f"Refusing to overwrite {OUT}")
    fold_path=ROOT/"data/splits/severity_lospco_folds.csv"
    roster_path=ROOT/"data/splits/severity_lospco_speaker_roster.csv"
    folds=read_csv(fold_path); roster=read_csv(roster_path)
    validation=validate_lospco_manifests(folds,roster)
    if len(folds)!=81*12: raise ValueError("Expected 972 fold rows")

    # Read and validate every channel's aligned L4 cache, then concatenate rows
    # at recording level. Missing source recordings are absent, never imputed.
    records=[]; matrices=[]; per_mic={}
    manifest={r["recording_id"]:r for r in read_csv(ROOT/"data/metadata/recording_manifest.csv")}
    for mic in MICS:
        folder=ROOT/f"features/wav2vec2_base_960h/{mic}"
        meta=read_csv(folder/"metadata.csv")
        arr=np.load(folder/"layer_4.npy",mmap_mode="r",allow_pickle=False)
        if arr.shape != (len(meta),768): raise ValueError(f"{mic}: bad feature shape {arr.shape}")
        ids=set()
        selected=[]; idx=[]
        for i,r in enumerate(meta):
            if r["speaker_id"] not in ELIGIBLE: continue
            if r["recording_id"] in ids: raise ValueError(f"{mic}: duplicate ID {r['recording_id']}")
            ids.add(r["recording_id"])
            src=manifest.get(r["recording_id"])
            if src is None or src["audio_readable"].lower()!="true": raise ValueError(f"{mic}: absent/unreadable source row")
            if any(r[k]!=src[sk] for k,sk in [("speaker_id","speaker_id"),("block_id","block_id"),("microphone_id","microphone_id")]): raise ValueError(f"{mic}: manifest alignment mismatch")
            if r["severity_label"]!=src["severity"] or r["microphone_id"]!=mic: raise ValueError(f"{mic}: label/channel mismatch")
            if r["model_id"]!="facebook/wav2vec2-base-960h" or r["model_revision"]!="22aad52d435eb6dbaf354bdad9b0da84ce7d6156" or r["pooling_method"]!="temporal_mean_valid_frames" or r["original_sample_rate"]!="16000": raise ValueError(f"{mic}: feature provenance mismatch")
            if not np.isfinite(arr[i]).all(): raise ValueError(f"{mic}: nonfinite embedding")
            selected.append({"recording_id":r["recording_id"],"speaker_id":r["speaker_id"],"severity_label":r["severity_label"],"block_id":r["block_id"],"microphone_id":mic})
            idx.append(i)
        per_mic[mic]=(selected, np.asarray(arr[idx],dtype=np.float32))
        records.extend(selected); matrices.extend(per_mic[mic][1])

    X=np.asarray(matrices,dtype=np.float32)
    if len(X)!=len(records): raise ValueError("pooled feature/metadata length mismatch")
    # Ensure the exact union consists of unique microphone-recording instances.
    keys=[(r["recording_id"],r["microphone_id"]) for r in records]
    if len(keys)!=len(set(keys)): raise ValueError("duplicate pooled recording/channel key")
    if {r["severity_label"] for r in records}!={*LABELS}: raise ValueError("pooled severity label coverage incomplete")

    OUT.mkdir(parents=True)
    shutil.copy2(fold_path,OUT/"81_fold_manifest.csv")
    shutil.copy2(roster_path,OUT/"speaker_roster.csv")
    conf={"experiment":"Wav2Vec2-Base Layer 4 + RBF SVM, UA-Speech, LOSPCO","model_id":"facebook/wav2vec2-base-960h","revision":"22aad52d435eb6dbaf354bdad9b0da84ce7d6156","layer":4,"embedding_dimension":768,"pooling":"temporal_mean_valid_frames","classifier":"sklearn.svm.SVC(kernel='rbf', C=1, gamma=1/(768*fold_training_population_variance))","folds":81,"microphones":list(MICS),"primary":"pooled recording-level examples across all locally valid speech microphones M2-M8; microphones retain recording-level identity","variance_scope":"population variance over all scalar values in training embedding matrix, recomputed in each fold","paper_reference_accuracy_percent":47.30,"speaker_roster_is_operational_reconstruction":True,"exclusions":{"M01":"user-specified","M09":"user-specified","M14":"user-specified"},"fold_validation":validation}
    with (OUT/"experiment_config.json").open("x") as f: json.dump(conf,f,indent=2); f.write("\n")
    # coverage at microphone x block granularity
    cover=[]
    for mic in MICS:
        rs=per_mic[mic][0]
        for block in ("B1","B2","B3"):
            sub=[r for r in rs if r["block_id"]==block]
            cover.append({"microphone_id":mic,"block_id":block,"recordings":len(sub),"speakers_present":len({r["speaker_id"] for r in sub}),"speaker_ids":";".join(sorted({r["speaker_id"] for r in sub}))})
    save_csv(OUT/"microphone_block_coverage.csv",cover)
    save_csv(OUT/"pooled_recording_manifest.csv",records)

    # one pooled model per fold; every mic recording follows its speaker split
    byfold={}
    for r in folds: byfold.setdefault(r["fold_id"],{})[r["speaker_id"]]=r["split"]
    preds=[]; fold_metrics=[]; cms=np.zeros((4,4),dtype=int)
    t0=time.time()
    for fi,(fold_id,assign) in enumerate(sorted(byfold.items()),1):
        train_idx=[i for i,r in enumerate(records) if assign[r["speaker_id"]]=="train"]
        test_idx=[i for i,r in enumerate(records) if assign[r["speaker_id"]]=="test"]
        train_sp={records[i]["speaker_id"] for i in train_idx}; test_sp={records[i]["speaker_id"] for i in test_idx}
        if train_sp & test_sp or len(train_sp)!=8 or len(test_sp)!=4: raise ValueError(f"{fold_id} speaker leakage/shape")
        if any(assign[r["speaker_id"]] != "train" for i,r in enumerate(records) if i in train_idx): raise ValueError("training recording split mismatch")
        if any(assign[r["speaker_id"]] != "test" for i,r in enumerate(records) if i in test_idx): raise ValueError("test recording split mismatch")
        xt=X[train_idx]; yt=[records[i]["severity_label"] for i in train_idx]
        xv=X[test_idx]; yv=[records[i]["severity_label"] for i in test_idx]
        if set(yt)!=set(LABELS): raise ValueError(f"{fold_id}: training class absent in pooled data")
        var,gamma=train_variance_gamma(xt)
        clf=SVC(kernel="rbf",C=1,gamma=gamma)
        clf.fit(xt,yt); yp=clf.predict(xv).tolist()
        cm,acc,mf1=metric_rows(yv,yp); cms+=cm
        fold_metrics.append({"fold_id":fold_id,"train_speakers":len(train_sp),"test_speakers":len(test_sp),"train_recordings":len(train_idx),"test_recordings":len(test_idx),"training_variance":var,"gamma":gamma,"C":1,"recording_accuracy":acc,"macro_f1":mf1})
        for i,p in zip(test_idx,yp):
            r=records[i]; preds.append({"fold_id":fold_id,**r,"true_severity":r["severity_label"],"predicted_severity":p})
        print(f"{fi}/81 {fold_id}: accuracy={acc:.4f}",flush=True)
    save_csv(OUT/"per_fold_metrics.csv",fold_metrics)
    save_csv(OUT/"recording_level_predictions.csv",preds)
    cm_rows=[{"true_severity":LABELS[i],"predicted_severity":LABELS[j],"count":int(cms[i,j])} for i in range(4) for j in range(4)]
    save_csv(OUT/"confusion_matrix.csv",cm_rows)
    y=[p["true_severity"] for p in preds]; yp=[p["predicted_severity"] for p in preds]
    pooled_acc=float(accuracy_score(y,yp)); pooled_f1=float(f1_score(y,yp,labels=LABELS,average="macro",zero_division=0))
    class_acc={lab:float(cms[i,i]/cms[i].sum()) if cms[i].sum() else 0 for i,lab in enumerate(LABELS)}
    aggregate={"completed_folds":len(fold_metrics),"pooled_recording_count":len(preds),"pooled_recording_accuracy":pooled_acc,"mean_81_fold_recording_accuracy":float(np.mean([r["recording_accuracy"] for r in fold_metrics])),"mean_81_fold_macro_f1":float(np.mean([r["macro_f1"] for r in fold_metrics])),"pooled_macro_f1":pooled_f1,"class_wise_pooled_accuracy":class_acc,"difference_from_47.30_percentage_points":100*pooled_acc-47.30,"elapsed_seconds":time.time()-t0}
    with (OUT/"aggregate_metrics.json").open("x") as f: json.dump(aggregate,f,indent=2); f.write("\n")

    # Separate single-channel diagnostics. Incomplete channels are clearly marked
    # and evaluated only on locally available recordings; no missing rows are made.
    diag=[]
    for mic in MICS:
        rs,xx=per_mic[mic]; lookup={r["recording_id"]:i for i,r in enumerate(rs)}
        mic_preds=[]; mic_fold=[]
        for fold_id,assign in sorted(byfold.items()):
            ti=[i for i,r in enumerate(rs) if assign[r["speaker_id"]]=="train"]
            vi=[i for i,r in enumerate(rs) if assign[r["speaker_id"]]=="test"]
            if not ti or not vi: continue
            xt=xx[ti]; yt=[rs[i]["severity_label"] for i in ti]; xv=xx[vi]; yv=[rs[i]["severity_label"] for i in vi]
            var,gamma=train_variance_gamma(xt); clf=SVC(kernel="rbf",C=1,gamma=gamma); clf.fit(xt,yt); yp=clf.predict(xv).tolist()
            cm,a,f=metric_rows(yv,yp); mic_fold.append((a,f))
            mic_preds.extend((truth,pred) for truth,pred in zip(yv,yp))
        if mic_preds:
            my=[p[0] for p in mic_preds]; mp=[p[1] for p in mic_preds]; mcm=confusion_matrix(my,mp,labels=LABELS)
            diag.append({"microphone_id":mic,"recordings":len(rs),"speakers_present":len({r['speaker_id'] for r in rs}),"folds_with_test_recordings":len(mic_fold),"pooled_accuracy":float(accuracy_score(my,mp)),"mean_fold_accuracy":float(np.mean([a for a,_ in mic_fold])),"mean_fold_macro_f1":float(np.mean([f for _,f in mic_fold])),"class_wise_accuracy":json.dumps({lab:float(mcm[i,i]/mcm[i].sum()) if mcm[i].sum() else None for i,lab in enumerate(LABELS)}),"status":"complete_roster" if len({r['speaker_id'] for r in rs})==12 else "partial_roster_diagnostic"})
        print(f"diagnostic {mic} finished",flush=True)
    save_csv(OUT/"per_microphone_diagnostics.csv",diag)
    make_report(aggregate,diag,cover,roster)
    print(json.dumps(aggregate,indent=2))

def make_report(agg,diag,coverage,roster):
    lines=["# Table 10 reproduction: Wav2Vec2-Base Layer 4 SVM", "", "## Result", "",f"- Completed folds: {agg['completed_folds']}/81",f"- Pooled recording accuracy: {100*agg['pooled_recording_accuracy']:.2f}%",f"- Mean fold macro-F1: {100*agg['mean_81_fold_macro_f1']:.2f}%",f"- Class accuracy: {json.dumps({k:round(v*100,2) for k,v in agg['class_wise_pooled_accuracy'].items()})}",f"- Difference from Table 10 47.30%: {agg['difference_from_47.30_percentage_points']:+.2f} percentage points", "", "## Microphone and block coverage", "", "M1 is the synchronization channel and contains no local WAVs. Speech recordings are supplied on M2-M8; all seven were included in the pooled primary condition. M2 and M4 are incomplete for the operational 12-speaker roster. The primary score is pooled recording-level SVM evaluation, not an average of channel accuracies. The paper does not specify a microphone-fusion formula, so pooled all-valid-channel evaluation is the operational interpretation.", "", "| Mic | Block | recordings | speakers |", "|---|---|---:|---|"]
    lines += [f"| {r['microphone_id']} | {r['block_id']} | {r['recordings']} | {r['speakers_present']} |" for r in coverage]
    lines += ["", "## Per-microphone diagnostics", "", "| Mic | recordings | speakers | folds | accuracy | mean fold accuracy | mean fold macro-F1 | status |", "|---|---:|---:|---:|---:|---:|---:|---|"]
    lines += [f"| {r['microphone_id']} | {r['recordings']} | {r['speakers_present']} | {r['folds_with_test_recordings']} | {100*r['pooled_accuracy']:.2f}% | {100*r['mean_fold_accuracy']:.2f}% | {100*r['mean_fold_macro_f1']:.2f}% | {r['status']} |" for r in diag]
    lines += ["", "## Speaker roster and deviations", "", "Operational roster: Very Low F03, M04, M12; Low F02, M07, M16; Medium F04, M05, M11; High F05, M08, M10. User-specified exclusions: M01, M09, M14. The paper's stated class counts and 81-fold arithmetic do not identify this roster; it is the project's operational reconstruction, not a paper-confirmed selection.", "", "The paper gives Table 10 accuracy 47.30%, SVM RBF, LOSPCO, and Layer 4. This run used the pinned local Wav2Vec2-Base checkpoint, cached temporal-mean 768-D Layer 4 features, C=1, fold-specific training-only variance gamma, and the existing 81 folds. Deviations/limits: only five microphones (M3, M5, M6, M7, M8) have complete roster coverage; M2/M4 contribute their valid available recordings to pooled training/testing and yield partial-roster diagnostics. Consequently this is not an exact microphone or speaker-selection reproduction. All B1-B3 locally available recordings were used. No missing audio/features were fabricated.", "", "See `experiment_config.json`, `microphone_block_coverage.csv`, `speaker_roster.csv`, `81_fold_manifest.csv`, `per_fold_metrics.csv`, `aggregate_metrics.json`, `recording_level_predictions.csv`, `confusion_matrix.csv`, and `per_microphone_diagnostics.csv` for full audit data."]
    with (OUT/"final_reproduction_report.md").open("x") as f: f.write("\n".join(lines)+"\n")

if __name__=="__main__": main()
