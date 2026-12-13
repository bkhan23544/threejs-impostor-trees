"""Build index.html (live entry) and Trees-WebGPU.html (offline, double-clickable copy).

Run from anywhere:  python3 tools/build.py
Edit tools/template.html, trees.wgsl, main.js or common.js, then rebuild.
"""
import base64, json, pathlib

here = pathlib.Path(__file__).resolve().parent
root = here.parent


def read(name):
    path = here / name if name in ('template.html', 'ao.json') else root / name
    return path.read_text()


modules = {}
for key, name in [('three', 'three.core'), ('geometry', 'BufferGeometryUtils'), ('skeleton', 'SkeletonUtils'),
                  ('three/addons/loaders/GLTFLoader.js', 'GLTFLoader'), ('orbit', 'OrbitControls')]:
    modules[key] = read('vendor/' + name + '.js').replace('../utils/BufferGeometryUtils.js', 'geometry').replace('../utils/SkeletonUtils.js', 'skeleton')
modules['tree'] = read('common.js')
modules['app'] = read('main.js')

ao = json.dumps(json.loads(read('ao.json')))
model = base64.b64encode((root / 'realistic_tree.glb').read_bytes()).decode()

# Offline single file: everything embedded.
html = (read('template.html')
        .replace('/*MODULES*/', json.dumps(modules).replace('</', '<\\/'))
        .replace('/*WGSL*/', read('trees.wgsl'))
        .replace('/*MODEL*/', model)
        .replace('/*AO*/', ao))
(root / 'Trees-WebGPU.html').write_text(html.replace('<!doctype html>', '<!doctype html>\n<!-- ' + read('vendor/LICENSE') + ' -->'))

# Live entry: ES modules loaded from ./vendor, model fetched from ./realistic_tree.glb.
imports = {key: './vendor/' + name + '.js' for key, name in [('three', 'three.core'), ('three/addons/loaders/GLTFLoader.js', 'GLTFLoader'), ('orbit', 'OrbitControls')]}
imports['tree'] = './common.js'
for name in ['BufferGeometryUtils', 'SkeletonUtils']:
    imports['./utils/' + name + '.js'] = './vendor/' + name + '.js'
template = read('template.html')
page = template.split('window.model =')[0].split('<script id="shader"')[0]
page += '<script>' + template.split('<script>')[1].split('window.model =')[0]
page += 'window.ao=' + ao + '</script>\n'
page += '<script type="importmap">' + json.dumps({'imports': imports}) + '</script>\n<script type="module" src="./main.js"></script>\n'
(root / 'index.html').write_text(page)
print('built index.html and Trees-WebGPU.html')
