# Small Flask demo to upload an image and run YOLO inference (uses ultralytics)
from flask import Flask, request, render_template_string, send_from_directory
import os
from ultralytics import YOLO
import cv2

app = Flask(__name__)
MODEL = None

HTML = '''
<!doctype html>
<title>Drone CV Demo</title>
<h2>Upload image for detection</h2>
<form method=post enctype=multipart/form-data>
  <input type=file name=file>
  <input type=submit value=Upload>
</form>
{% if img %}
  <h3>Result:</h3>
  <img src="{{ img }}" style="max-width:80%%;">
{% endif %}
'''

@app.route('/', methods=['GET','POST'])
def index():
    global MODEL
    out_url = None
    if request.method == 'POST':
        f = request.files['file']
        os.makedirs('uploads', exist_ok=True)
        path = os.path.join('uploads', f.filename)
        f.save(path)
        if MODEL is None:
            try:
                MODEL = YOLO('yolov8n.pt')
            except Exception as e:
                return '<h3>Error loading model. Install ultralytics and download yolov8n weights.</h3><pre>%s</pre>'%e
        results = MODEL(path, conf=0.25)
        for r in results:
            img = r.plot()
            os.makedirs('outputs', exist_ok=True)
            outp = 'outputs/result.jpg'
            cv2.imwrite(outp, img[:,:,::-1])
            out_url = '/outputs/result.jpg'
    return render_template_string(HTML, img=out_url)

@app.route('/outputs/<path:p>')
def outputs(p):
    return send_from_directory('outputs', p)

if __name__ == '__main__':
    app.run(debug=True)
