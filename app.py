from flask import Flask, render_template, request, redirect, url_for, abort, send_file
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile, is_zipfile
from threading import Lock
import json, tempfile
from exploration import explore
from load_data import ARCHIVE, MANIFEST, load_data, summary, prepare, preprocess

from perceptron_and import run as run_and
from perceptron_or import run as run_or

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 1024**3
ROOT = Path(__file__).resolve().parent
LOCK = Lock()
NAV = [('Workspace', [('home', 'Home', '/'), ('load', 'Load Dataset', '/load-data'), ('exploration', 'Exploratory Analysis', '/exploration')]), ('Perceptron', [('and','AND Gate','/perceptron/and'),('or','OR Gate','/perceptron/or'),('xor','MLP XOR','/mlp-xor')]),('Image classification',[('mlp','MLP Classifier','/classifier/mlp'),('cnn','Custom CNN','/classifier/cnn'),('efficientnet','EfficientNetB0','/classifier/efficientnet'),('resnet50','ResNet50','/classifier/resnet50'),('convnext','ConvNeXt-Tiny','/classifier/convnext'),('comparison','Model Comparison','/comparison')])]

@app.context_processor
def navigation():
    return {'nav': NAV}

@app.route('/')
def home():
    return render_template('home.html', page='home', s=summary())

@app.route('/load-data', methods=['GET', 'POST'])
def data():
    error = None
    if request.method == 'POST':
        with LOCK:
            tmp = None
            try:
                f = request.files.get('dataset')
                if f and f.filename:
                    ARCHIVE.parent.mkdir(exist_ok=True)
                    with tempfile.NamedTemporaryFile(dir=ARCHIVE.parent, suffix='.zip', delete=False) as t:
                        tmp = Path(t.name)
                    f.save(tmp)
                    if not is_zipfile(tmp):
                        raise ValueError('Select a valid ZIP archive.')
                    m = prepare(tmp, save=False)
                    tmp.replace(ARCHIVE)
                    load_data.cache_clear(); explore.cache_clear()
                    MANIFEST.write_text(json.dumps(m, indent=2))
                else:
                    load_data.cache_clear(); explore.cache_clear()
                    prepare()
                return redirect(url_for('data'))
            except Exception as e:
                error = str(e)
                load_data.cache_clear(); explore.cache_clear()
            finally:
                if tmp: tmp.unlink(missing_ok=True)
    m = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else None
    return render_template('load_data.html', page='load', s=summary(), m=m, error=error,
                           source_code=(ROOT/'load_data.py').read_text(encoding='utf-8'))

@app.route('/exploration')
def exploration():
    with LOCK:
        d=explore()
    return render_template('exploration.html', page='exploration', d=d, source_code=(ROOT/'exploration.py').read_text(encoding='utf-8'))

@app.route('/sample/<int:index>')
def sample(index):
    rows, _ = load_data()
    if index >= len(rows): abort(404)
    return image_response(rows[index]['path'])

@app.route('/test-sample/<int:index>')
def test_sample(index):
    if not MANIFEST.exists(): abort(404)
    m = json.loads(MANIFEST.read_text())
    if index >= len(m['test']): abort(404)
    return image_response(m['test'][index]['path'])

def image_response(path):
    with ZipFile(ARCHIVE) as z:
        im = preprocess(z.read(path))
    out = BytesIO()
    im.save(out, 'PNG')
    out.seek(0)
    return send_file(out, mimetype='image/png')

@app.route('/classifier/<kind>')
def classifier(kind):
    if kind not in ('mlp','cnn','resnet50','efficientnet','convnext'): abort(404)
    filename={'mlp':'MLP.py','cnn':'CNN.py'}.get(kind,kind+'.py')
    code=(ROOT/filename).read_text(encoding='utf-8')+'\n\n# Model definitions\n'+(ROOT/'model.py').read_text(encoding='utf-8')+'\n\n# Shared training pipeline\n'+(ROOT/'train.py').read_text(encoding='utf-8')
    return render_template(f'{kind}.html',page=kind,source_code=code)

@app.route('/comparison')
def comparison():
    from compare_models import collect
    _, status = collect()
    return render_template('comparison.html', page='comparison', status=status, source_code=(ROOT/'compare_models.py').read_text(encoding='utf-8'))

@app.route('/mlp-xor')
def xor_gate():
    from mlp_xor import run
    with LOCK:
        r=run()
    return render_template('mlp_xor.html',page='xor',r=r,source_code=(ROOT/'mlp_xor.py').read_text(encoding='utf-8'))

@app.route('/perceptron/<gate>')
def perceptron(gate):
    if gate not in ('and','or'): abort(404)
    r=(run_and if gate=='and' else run_or)()
    return render_template(f'perceptron_{gate}.html',page=gate,r=r,source_code=(ROOT/f'perceptron_{gate}.py').read_text(encoding='utf-8'))

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000, debug=False)
