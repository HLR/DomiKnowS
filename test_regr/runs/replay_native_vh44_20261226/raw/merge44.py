from pathlib import Path
import json,shutil
dest=Path("batch/virtualhome")
archive=Path("initial")
def install(stage, jobs, folder, target):
    base=Path('../vh44'+stage)
    for job in json.loads((base/jobs).read_text()):
        label=job.get("label",job["key"])
        source=base/"batch/virtualhome"/folder
        r=json.loads((source/(label+".json")).read_text())
        assert r["key"]==job["key"] and r["status"]=="completed",(label,r['status'])
        assert (source/(label+".tsv.gz")).stat().st_size>0
        marker=archive/target/(label+".installed")
        if marker.exists():continue
        for sub in (Path('.'),Path('prefix')):
            original=dest/target/sub
            backup=archive/target/sub
            backup.mkdir(parents=True,exist_ok=True)
            for f in original.glob(label+".*"):
                assert not (backup/f.name).exists()
                f.rename(backup/f.name)
        for f in source.glob(label+".*"):
            shutil.copy2(f,dest/target/f.name)
        marker.write_text(str(source))
        print('installed',target,label)
install("wash","full.json","reconstructed30","reconstructed30")
install("wash","isolates.json","isolated30","extra")

