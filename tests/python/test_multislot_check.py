import hashlib
import importlib.util
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('check',ROOT/'tools/multislot_16k_check.py')
check=importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)


def stats():
    return {'model':check.MODEL,'slots':{'configured':2,'capacity':2,'busy':1,'context_per_slot':150000,
            'details':[{'index':0,'active_request':{'id':'chatcmpl-a','phase':'decode'},'last_request':None},
                       {'index':1,'active_request':None,'last_request':{'id':'chatcmpl-b','finish':'stop',
                        'prompt_tokens':16384,'generated_tokens':375,'reused_tokens':16384}}]},
            'kv':{'max_tokens':150000},'queue':{'running':True,'waiting':1}}


class NativeClientTests(unittest.TestCase):
    def test_native_capacity_and_queue_are_distinct(self):
        m=check.adapt_native_metrics(stats())
        self.assertEqual(check.read_capacity(m)[:2],(2,2))
        self.assertEqual(m['live']['running'],1)
        self.assertEqual(m['live']['queued'],1)
    def test_native_request_ids_are_preserved(self):
        m=check.adapt_native_metrics(stats())
        self.assertEqual(check.active_slot_rows(m),[{'slot':0,'native_id':'chatcmpl-a','phase':'decode'}])
        row=check.request_record(m,'msg_b')
        self.assertEqual(row['generated'],375)
        self.assertEqual(row['reused'],16384)
        self.assertEqual(row['slot'],1)
    def test_wrong_context_fails(self):
        s=stats();s['slots']['context_per_slot']=350000
        with self.assertRaises(RuntimeError):check.read_capacity(check.adapt_native_metrics(s))
    def test_metrics_reads_native_endpoint_only(self):
        body=io.BytesIO(json.dumps(stats()).encode())
        with patch.object(check.urllib.request,'urlopen',return_value=body) as opened:
            m=check.api('http://127.0.0.1:8003','/metrics')
        self.assertEqual(opened.call_args.args[0].full_url,'http://127.0.0.1:8003/v1/stats')
        self.assertEqual(m['engine']['context'],150000)
    def test_public_fixture_checksums_and_counts(self):
        rows=json.loads(check.FIXTURE_PATH.read_text())
        self.assertEqual(len(rows),3)
        for row in rows:
            self.assertEqual(row['input_tokens'],16384)
            self.assertEqual(hashlib.sha256(row['content'].encode()).hexdigest(),row['sha256'])
            self.assertIn(check.MARKER,row['content'])

if __name__=='__main__':unittest.main()
