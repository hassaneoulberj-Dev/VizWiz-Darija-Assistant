"""Vérifie le protocole HTTP sans GPU et sans téléchargement de modèle."""
import io
import json
from pathlib import Path
import threading
import unittest
import urllib.error
import urllib.request
from PIL import Image
from server import CaptionServer, MAX_UPLOAD


class FakeEngine:
    model_name = 'test-engine'
    device = 'cpu'
    def caption(self, image):
        assert image.mode == 'RGB'
        return 'a red square'


class HttpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server=CaptionServer(('127.0.0.1',0),FakeEngine(),'test-only-code')
        cls.thread=threading.Thread(target=cls.server.serve_forever,daemon=True)
        cls.thread.start()
        cls.base=f'http://127.0.0.1:{cls.server.server_port}'
        buffer=io.BytesIO()
        Image.new('RGB',(64,40),'red').save(buffer,format='JPEG')
        cls.image=buffer.getvalue()
    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown();cls.server.server_close();cls.thread.join()
    def call(self,path='/health',data=None,token='test-only-code',headers=None):
        h={'X-API-Key':token,'Content-Type':'image/jpeg'}
        h.update(headers or {})
        request=urllib.request.Request(self.base+path,data=data,headers=h)
        try: response=urllib.request.urlopen(request,timeout=10)
        except urllib.error.HTTPError as error: response=error
        with response: return response.status,json.loads(response.read())
    def test_health(self):
        code,body=self.call();self.assertEqual(code,200);self.assertTrue(body['ready'])
    def test_missing_token(self): self.assertEqual(self.call(token='')[0],401)
    def test_wrong_token(self): self.assertEqual(self.call(token='bad')[0],401)
    def test_valid_photo(self):
        code,body=self.call('/caption',self.image)
        self.assertEqual(code,200);self.assertEqual(body['caption'],'a red square')
        self.assertEqual(body['language'],'en')
    def test_corrupt_photo(self): self.assertEqual(self.call('/caption',b'not an image')[0],400)
    def test_empty_photo(self): self.assertEqual(self.call('/caption',b'')[0],413)
    def test_wrong_type(self): self.assertEqual(self.call('/caption',self.image,headers={'Content-Type':'text/plain'})[0],415)
    def test_large_body_rejected_before_read(self):
        self.assertEqual(self.call('/caption',b'x',headers={'Content-Length':str(MAX_UPLOAD+1)})[0],413)
    def test_not_found(self): self.assertEqual(self.call('/unknown')[0],404)
    def test_busy(self):
        with self.server.inference_lock:
            self.assertEqual(self.call('/caption',self.image)[0],503)
    def test_recovers_after_bad_photo(self):
        self.call('/caption',b'bad')
        self.assertEqual(self.call('/caption',self.image)[0],200)


if __name__=='__main__': unittest.main(verbosity=2)
