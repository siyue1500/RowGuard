"""Synthetic report fixtures. No user images or live websites needed."""

import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

from rowguard.fruit_report import write_report


def sample(group="left", count=2):
    fruits = []
    for index in range(count + 1):
        fruits.append(
            dict(
                id=f"{group}-{index:04d}",
                frame=index,
                views=2,
                confidence=0.88,
                color="orange" if index < count else "unknown",
                status="counted" if index < count else "review",
                reason="通过" if index < count else "只有一个视角",
                depth_mm=712,
                thumb=f"{group}/样本 {index}.jpg",
                volume_cm3=15.5 if index == 0 and count else None,
                weight_g=None,
            )
        )
    return dict(
        group=group,
        frames=50,
        fruits=fruits,
        counts=dict(red=0, orange=count, yellow=0, green=0),
        total=count,
        review=1,
        excluded=0,
        measured=int(count > 0),
        weighed=0,
        volume_cm3=15.5 if count else None,
        weight_g=None,
        annotated=group != "right",
    )


class Report(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name) / "测试"

    def test_html_safe_and_local(self):
        group = sample()
        danger = '</script><script>alert("!&")</script>'
        group["fruits"][0]["id"] = danger
        group["fruits"][1]["thumb"] = r"..\outside.png"
        group["fruits"][2]["thumb"] = "https://example.org/file"
        group["fruits"][2]["cache"] = object()
        path = write_report(self.out, [group])
        self.assertEqual(path, self.out / "report.html")
        text = path.read_text(encoding="utf-8")
        self.assertNotIn(danger, text)
        self.assertNotIn("https://", text)
        self.assertNotIn("outside.png", text)
        rows = json.loads(re.search(r'id="records">(.*?)</script>', text).group(1))[0]["fruits"]
        self.assertEqual(rows[0]["id"], danger)
        self.assertEqual(rows[0]["thumb"], "./left/%E6%A0%B7%E6%9C%AC%200.jpg")
        self.assertEqual(rows[1]["thumb"], "")
        self.assertEqual(rows[2]["thumb"], "")
        self.assertNotIn("cache", rows[2])

    def test_invalid_group(self):
        for groups in ([], [sample(), sample()], [sample("../bad")], [sample(r"C:\images")]):
            with self.assertRaises(ValueError):
                write_report(self.out, groups)

    @unittest.skipUnless(shutil.which("node"), "Optional JS smoke test requires Node")
    def test_group_navigation(self):
        # Execute the actual offline JS with a minimal in-memory DOM.
        path = write_report(
            self.out,
            [
                dict(sample("left", 23), detector="onnx", detector_config={"name": "tomato.onnx"}),
                dict(sample("right", 0), annotation_warning="bad size"),
                sample("left_4k", 1),
            ],
        )
        text = path.read_text(encoding="utf-8")
        data, js = re.findall(r"<script[^>]*>(.*?)</script>", text, re.S)
        fake_dom = """
        const assert=require('node:assert/strict');
        class Element{
          constructor(){this.children=[];this.dataset={};this.style={};this.value=''}
          append(e){this.children.push(e)}
          replaceChildren(){this.children=[]}
          setAttribute(k,v){this[k]=v}
          removeAttribute(k){delete this[k]}
          scrollIntoView(){}
          showModal(){this.open=true}
        }
        const elements={};
        const document={
          createElement:()=>new Element(),
          getElementById:id=>elements[id]??=new Element(),
        };
        document.getElementById("records").textContent="""
        verify = """
        assert.equal($('total').textContent,'23');
        assert.match($('frames').textContent,/ONNX.*tomato.onnx/);
        assert.equal($('warning').hidden,true);
        assert.equal($('results').children.length,20);
        assert.match($('measurements').children[0].children[1].textContent,/部分覆盖/);
        assert.match($('measurements').children[1].children[1].textContent,/称重/);
        $('next').onclick();assert.equal($('results').children.length,3);
        $('search').value='LEFT-0002';$('search').oninput();
        assert.equal($('results').children.length,1);
        $('results').children[0].children[0].children[0].onclick();
        assert.equal($('photo').open,true);
        assert.match($('photoTitle').textContent,/left-0002/);
        $('colors').children[0].onclick();assert.equal(filtered.length,0);
        $('reset').onclick();assert.equal(filtered.length,24);
        $('state').value='review';$('state').onchange();assert.equal(filtered.length,1);
        $('groups').children[1].onclick();assert.equal($('total').textContent,'0');
        assert.equal($('annotated').hidden,true);assert.equal($('annotated').href,undefined);
        assert.equal($('obsFile').href,'./right/observations.csv');
        assert.equal($('warning').hidden,false);
        $('groups').children[2].onclick();assert.equal($('total').textContent,'1');
        assert.equal($('fruitFile').href,'./left_4k/fruits.csv');
        assert.equal($('annotated').href,'./left_4k/annotated.jpg');
        assert.equal($('results').children[0].children[1].textContent,'left_4k-0000');
        """
        check = subprocess.run(
            [shutil.which("node"), "-"],
            input=(fake_dom + json.dumps(data) + ";\n" + js + verify).encode("utf-8"),
            timeout=15,
            capture_output=True,
        )
        self.assertEqual(check.returncode, 0, check.stderr.decode("utf-8", errors="replace"))
