from pathlib import Path
import sys,subprocess
root=Path(__file__).parent
subprocess.run(["ssh","-o","BatchMode=yes","gpu2","bash -s"],input=(root/(sys.argv[1]+".sh")).read_text().encode(),check=True)
