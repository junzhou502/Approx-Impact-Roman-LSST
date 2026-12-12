"""Build plot.ipynb from plot.py (percent format: '# %%' code cells, '# %% [markdown]' text cells).

The notebook therefore contains exactly the code of plot.py, split into cells.
Usage: python build_notebook.py   (writes plot.ipynb next to this file; refuses to overwrite)
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
src = os.path.join(HERE, 'plot.py')
dst = os.path.join(HERE, 'plot.ipynb')
if os.path.exists(dst) and '--force' not in sys.argv:
    sys.exit('plot.ipynb exists; pass --force to rebuild it')

cells, cur, kind = [], [], None


def flush():
    global cur
    if kind is None:
        cur = []
        return
    lines = cur
    while lines and not lines[-1].strip():
        lines = lines[:-1]
    while lines and not lines[0].strip():
        lines = lines[1:]
    if kind == 'markdown':
        lines = [l[2:] if l.startswith('# ') else l.lstrip('#') for l in lines]
    text = '\n'.join(lines)
    src_lines = [l + '\n' for l in text.split('\n')]
    if src_lines:
        src_lines[-1] = src_lines[-1].rstrip('\n')
    cell = dict(cell_type=kind, metadata={}, source=src_lines)
    if kind == 'code':
        cell.update(execution_count=None, outputs=[])
    cells.append(cell)
    cur = []


for line in open(src).read().split('\n'):
    if line.startswith('# %% [markdown]'):
        flush()
        kind = 'markdown'
    elif line.startswith('# %%'):
        flush()
        kind = 'code'
    else:
        cur.append(line)
flush()

nb = dict(cells=cells, nbformat=4, nbformat_minor=5,
          metadata=dict(kernelspec=dict(display_name='cocoa', language='python', name='cocoa'),
                        language_info=dict(name='python')))
for i, c in enumerate(nb['cells']):
    c['id'] = f'cell-{i:02d}'
with open(dst, 'w') as f:
    json.dump(nb, f, indent=1)
print('wrote', dst, len(cells), 'cells')
