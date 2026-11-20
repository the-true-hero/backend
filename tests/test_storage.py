"""S3 instance ownership, concurrent initialization and failure semantics."""

import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock, patch

from botocore.exceptions import ClientError
from truehero.settings import StorageSettings
from truehero.storage import S3Client


class StorageTests(unittest.TestCase):
    def setUp(self):
        self.settings = StorageSettings("http://s3", "images", "us-east-1")

    def test_concurrent_operations_share_one_lazy_client_and_settings(self):
        sdk = Mock()
        sdk.get_object.return_value = {"Body": b"image"}
        with (
            patch("truehero.storage.boto3.client", return_value=sdk) as create,
            patch.object(
                StorageSettings, "from_env", return_value=self.settings
            ) as load,
        ):
            store = S3Client()
            create.assert_not_called()
            load.assert_not_called()
            with ThreadPoolExecutor(8) as pool:
                results = list(
                    pool.map(lambda _: store.get("queries/image"), range(16))
                )
            self.assertTrue(all(result == {"Body": b"image"} for result in results))
            create.assert_called_once()
            load.assert_called_once()
            self.assertEqual(create.call_args.kwargs["endpoint_url"], "http://s3")
            sdk.get_object.assert_called_with(Bucket="images", Key="queries/image")
            store.put("queries/image", b"image", "image/png")
            sdk.put_object.assert_called_once_with(
                Bucket="images",
                Key="queries/image",
                Body=b"image",
                ContentType="image/png",
            )
            store.close()

    def test_instances_keep_separate_configuration_and_clients(self):
        first_sdk, second_sdk = Mock(), Mock()
        other = StorageSettings("http://other-s3", "other-images", "us-west-2")
        with patch(
            "truehero.storage.boto3.client", side_effect=[first_sdk, second_sdk]
        ) as create:
            first, second = S3Client(self.settings), S3Client(other)
            first.get("a")
            second.get("b")
            first.get("c")
            self.assertEqual(create.call_count, 2)
            self.assertEqual(
                create.call_args_list[1].kwargs["endpoint_url"], other.endpoint
            )
            self.assertEqual(
                create.call_args_list[1].kwargs["region_name"], other.region
            )
            first_sdk.get_object.assert_called_with(Bucket="images", Key="c")
            second_sdk.get_object.assert_called_once_with(
                Bucket="other-images", Key="b"
            )
            first.close()
            second.close()

    def test_close_is_idempotent_and_closed_instances_reject_io(self):
        with patch("truehero.storage.boto3.client") as create:
            store = S3Client(self.settings)
            store.connect()
            store.close()
            store.close()
            create.return_value.close.assert_called_once()
            with self.assertRaisesRegex(RuntimeError, "closed"):
                store.get("queries/image")
            unused = S3Client()
            unused.close()
            self.assertEqual(create.call_count, 1)

    def test_exists_only_treats_missing_objects_as_absent(self):
        with patch("truehero.storage.boto3.client") as create:
            store = S3Client(self.settings)
            self.assertTrue(store.exists("queries/image"))
            sdk = create.return_value
            for status in (404, 403):
                sdk.head_object.side_effect = ClientError(
                    {
                        "Error": {"Code": str(status)},
                        "ResponseMetadata": {"HTTPStatusCode": status},
                    },
                    "HeadObject",
                )
                if status == 404:
                    self.assertFalse(store.exists("queries/image"))
                else:
                    with self.assertRaises(ClientError):
                        store.exists("queries/image")
            store.close()

    def test_bulk_delete_chunks_requests_and_reports_s3_errors(self):
        ids = [f"{number:064x}" for number in range(1001)]
        with patch("truehero.storage.boto3.client") as create:
            sdk = create.return_value
            sdk.delete_objects.return_value = {}
            store = S3Client(self.settings)
            self.assertEqual(store.delete_many(ids), 1001)
            batches = [
                call.kwargs["Delete"]["Objects"]
                for call in sdk.delete_objects.call_args_list
            ]
            self.assertEqual([len(batch) for batch in batches], [1000, 1])
            self.assertEqual(batches[1][0]["Key"], S3Client.key(ids[-1]))
            sdk.delete_objects.return_value = {"Errors": [{"Code": "AccessDenied"}]}
            with self.assertRaisesRegex(RuntimeError, "S3 batch delete failed"):
                store.delete_many(ids[:1])
            store.close()

    def test_bulk_delete_validates_all_ids_before_any_io(self):
        with patch("truehero.storage.boto3.client") as create:
            store = S3Client()
            self.assertEqual(store.delete_many([]), 0)
            with self.assertRaises(ValueError):
                store.delete_many(["a" * 64] * 1000 + ["invalid"])
            create.assert_not_called()
            self.assertEqual(S3Client.key("a" * 64), "originals/" + "a" * 64)
            store.close()
