"""Run the paired CPU trials one seed at a time, in separate processes."""
import subprocess,sys,shutil,tempfile
from pathlib import Path
with tempfile.TemporaryDirectory() as td:
    root=Path(td)
    for name in ('train.py','model.py','ckpt.py','confirm.py','cm.py'):
        shutil.copyfile(name,root/name)
    for directory in ('cfg','data'):
        shutil.copytree(directory,root/directory)
    (root/'evidence').mkdir()
    shutil.copyfile('evidence/prepare_seconds.txt',root/'evidence/prepare_seconds.txt')
    dest=Path('evidence/serial')
    dest.mkdir(parents=True,exist_ok=True)
    for i in range(3):
        subprocess.run([sys.executable,'confirm.py',str(i)],cwd=root,check=True)
        shutil.copyfile(root/'evidence'/f'confirm{i}.json',dest/f'confirm{i}.json')
