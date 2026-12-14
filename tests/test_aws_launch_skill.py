import importlib.util
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from botocore.session import Session
from botocore.stub import Stubber

SKILL = Path(__file__).resolve().parents[1] / "skills/launch-aws-instance"
spec = importlib.util.spec_from_file_location(
    "check_release", SKILL / "scripts/check_release.py"
)
release = importlib.util.module_from_spec(spec)
spec.loader.exec_module(release)


class LaunchReleaseTests(unittest.TestCase):
    def setUp(self):
        self.record = {
            "ami_id": "ami-0123456789abcdef0",
            "ami_owner": "123456789012",
            "account": "123456789012",
            "region": "us-east-1",
            "template_id": "lt-0123456789abcdef0",
            "template_version": 2,
            "market": "spot",
            "architecture": "x86_64",
            "instance_type": "p6-b300.48xlarge",
        }

    def test_offline_record_and_mutable_template(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "release.json"
            p.write_text(json.dumps(self.record))
            self.assertEqual(release.load_release(p), self.record)
            p.write_text(json.dumps({**self.record, "template_version": "$Latest"}))
            with self.assertRaisesRegex(ValueError, "template_version"):
                release.load_release(p)

    def test_read_only_lookup_and_image_drift(self):
        r = self.record
        session = Session()
        ec2 = session.create_client(
            "ec2",
            region_name=r["region"],
            aws_access_key_id="test",
            aws_secret_access_key="test",
        )
        sts = Mock()
        sts.get_caller_identity.return_value = {"Account": r["account"]}
        for image_id in (r["ami_id"], "ami-1123456789abcdef0"):
            with self.subTest(image_id=image_id), Stubber(ec2) as stub:
                stub.add_response(
                    "describe_images",
                    {
                        "Images": [
                            {
                                "ImageId": r["ami_id"],
                                "Architecture": "x86_64",
                                "State": "available",
                                "RootDeviceType": "ebs",
                                "RootDeviceName": "/dev/sda1",
                            }
                        ]
                    },
                    {"ImageIds": [r["ami_id"]], "Owners": [r["ami_owner"]]},
                )
                stub.add_response(
                    "describe_launch_template_versions",
                    {
                        "LaunchTemplateVersions": [
                            {
                                "LaunchTemplateData": {
                                    "ImageId": image_id,
                                    "InstanceType": r["instance_type"],
                                }
                            }
                        ]
                    },
                    {"LaunchTemplateId": r["template_id"], "Versions": ["2"]},
                )
                if image_id == r["ami_id"]:
                    self.assertEqual(
                        release.verify(r, sts, ec2)["template"], r["template_id"] + ":2"
                    )
                else:
                    with self.assertRaisesRegex(ValueError, "differs"):
                        release.verify(r, sts, ec2)
                stub.assert_no_pending_responses()
        sts.get_caller_identity.return_value = {"Account": "000000000000"}
        with self.assertRaisesRegex(ValueError, "account"):
            release.verify(r, sts, ec2)
