import io
import unittest

import demo_app


class HealthRouteTests(unittest.TestCase):
    def request(self, path, method="GET"):
        response = {}

        def start_response(status, headers):
            response["status"] = status
            response["headers"] = dict(headers)

        body = b"".join(demo_app.app({
            "REQUEST_METHOD": method,
            "PATH_INFO": path,
            "wsgi.input": io.BytesIO(),
            "CONTENT_LENGTH": "0",
        }, start_response))
        return response, body

    def test_liveness_is_healthy(self):
        response, body = self.request("/livez")

        self.assertEqual(response["status"], "200 OK")
        self.assertEqual(body, b"ok\n")

    def test_readiness_is_healthy_when_corpus_is_loaded(self):
        response, body = self.request("/readyz")

        self.assertEqual(response["status"], "200 OK")
        self.assertEqual(body, b"ok\n")

    def test_readiness_fails_when_corpus_is_empty(self):
        original_chunks = demo_app.CHUNKS
        try:
            demo_app.CHUNKS = []
            response, body = self.request("/readyz")
        finally:
            demo_app.CHUNKS = original_chunks

        self.assertEqual(response["status"], "503 Service Unavailable")
        self.assertEqual(body, b"corpus not loaded\n")

    def test_head_health_request_has_no_body(self):
        response, body = self.request("/livez", method="HEAD")

        self.assertEqual(response["status"], "200 OK")
        self.assertEqual(body, b"")
        self.assertEqual(response["headers"]["Content-Length"], "3")


if __name__ == "__main__":
    unittest.main()
