"""
Unit tests for Fake News Detection project
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import unittest
from train_model import load_data, generate_synthetic_data, predict, train_and_evaluate, save_model, load_model


class TestDataLoading(unittest.TestCase):
    def test_synthetic_data_shape(self):
        df = generate_synthetic_data(n=200)
        self.assertEqual(len(df), 200)
        self.assertIn('text', df.columns)
        self.assertIn('label', df.columns)

    def test_synthetic_data_balance(self):
        df = generate_synthetic_data(n=200)
        self.assertEqual((df.label == 0).sum(), 100)
        self.assertEqual((df.label == 1).sum(), 100)

    def test_load_data_returns_dataframe(self):
        df = load_data()
        self.assertFalse(df.empty)
        self.assertIn('text', df.columns)
        self.assertIn('label', df.columns)


class TestModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        df = load_data()
        cls.model, cls.results = train_and_evaluate(df)

    def test_model_accuracy_above_threshold(self):
        for name, acc in self.results.items():
            self.assertGreater(acc, 0.7, f"{name} accuracy too low: {acc}")

    def test_predict_returns_label_and_confidence(self):
        label, conf = predict("Scientists confirm breakthrough in renewable energy research.", self.model)
        self.assertIn(label, ["REAL ✅", "FAKE ❌"])
        self.assertGreater(conf, 0)
        self.assertLessEqual(conf, 100)

    def test_save_and_load_model(self):
        save_model(self.model, '/tmp/test_model.pkl')
        loaded = load_model('/tmp/test_model.pkl')
        label, conf = predict("test article text here", loaded)
        self.assertIn(label, ["REAL ✅", "FAKE ❌"])


class TestFlaskApp(unittest.TestCase):
    def setUp(self):
        import app as flask_app
        flask_app.app.config['TESTING'] = True
        self.client = flask_app.app.test_client()

    def test_home_page_returns_200(self):
        response = self.client.get('/')
        self.assertEqual(response.status_code, 200)

    def test_predict_endpoint_valid_input(self):
        import json
        response = self.client.post('/predict',
            data=json.dumps({'text': 'Scientists publish groundbreaking research on climate change.'}),
            content_type='application/json')
        data = json.loads(response.data)
        self.assertIn('label', data)
        self.assertIn('confidence', data)
        self.assertIn(data['label'], ['FAKE', 'REAL'])

    def test_predict_endpoint_short_input(self):
        import json
        response = self.client.post('/predict',
            data=json.dumps({'text': 'hi'}),
            content_type='application/json')
        self.assertEqual(response.status_code, 400)

    def test_api_endpoint(self):
        import json
        response = self.client.post('/api/predict',
            data=json.dumps({'text': 'Government announces new health policy affecting millions of citizens.'}),
            content_type='application/json')
        data = json.loads(response.data)
        self.assertIn('prediction', data)
        self.assertIn(data['prediction'], ['fake', 'real'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
