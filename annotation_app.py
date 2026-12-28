"""Local-only sentence annotation. This module never loads model outputs."""
import csv, hashlib, io, os, tempfile, threading
from pathlib import Path
from flask import Flask, request, jsonify, render_template, abort, send_file

ROOT = Path(__file__).resolve().parent
QUEUE = ROOT/'data/annotated/sentence_review.csv'
LABELS = ('negative','neutral','positive')
LOCK = threading.Lock()


def read_queue(path):
    raw = path.read_bytes()
    records = list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))
    for row in records:
        row.setdefault('review_status','')
    return records,hashlib.sha256(raw).hexdigest()


def write_queue(path,rows):
    with tempfile.NamedTemporaryFile('w',dir=path.parent,encoding='utf-8',newline='',delete=False) as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name,path)


def create_app(path=QUEUE):
    app = Flask(__name__)
    app.config.update(TRUSTED_HOSTS=['127.0.0.1','localhost'],MAX_CONTENT_LENGTH=16384)

    @app.after_request
    def protect(response):
        response.headers['Cache-Control']='no-store'
        response.headers['X-Frame-Options']='DENY'
        response.headers['Cross-Origin-Resource-Policy']='same-origin'
        return response

    @app.get('/')
    def home():
        return render_template('annotate.html')

    @app.get('/api/queue')
    def queue():
        rows,version = read_queue(path)
        return jsonify(version=version,items=[dict(id=r['sentence_id'],text=r['sentence'],
            choice=r['human_label'] or r['review_status'],notes=r['notes']) for r in rows])

    @app.post('/api/save')
    def save():
        if request.headers.get('Origin',request.host_url.rstrip('/'))!=request.host_url.rstrip('/'):
            abort(403)
        data = request.get_json()
        if (not isinstance(data,dict) or data.get('choice') not in (*LABELS,'mixed','skipped','')
            or not isinstance(data.get('notes'),str) or len(data['notes'])>2000):
            abort(400)
        with LOCK:
            rows,version = read_queue(path)
            if data.get('version')!=version:
                return jsonify(error='Another edit was saved. Reload to see the latest version.'),409
            row = next((r for r in rows if r['sentence_id']==data.get('id')),None)
            if row is None:
                abort(404)
            backup = path.with_suffix('.initial.csv')
            if not backup.exists():
                with backup.open('xb') as f:
                    f.write(path.read_bytes())
            choice = data['choice']
            row.update(human_label=choice if choice in LABELS else '',
                       review_status='' if choice in LABELS else choice,notes=data['notes'])
            write_queue(path,rows)
            return jsonify(version=hashlib.sha256(path.read_bytes()).hexdigest())

    @app.get('/export')
    def export():
        return send_file(
            path,as_attachment=True,download_name='sentence_review.csv')

    return app


if __name__=='__main__':
    create_app().run(host='127.0.0.1',port=8765,debug=False,use_reloader=False)
