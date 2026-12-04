import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.regex.Pattern;

/** Java 17+ smoke client for the published GeoPolicy V5 response contract. */
public class GeoPolicyClient {
    public static void main(String[] args) throws Exception {
        if (args.length != 5 && args.length != 6) {
            throw new IllegalArgumentException(
                "usage: GeoPolicyClient.java SERVICE_URL FIXED_JSON TARGET DECISION CHECKPOINT_SHA256 [WRIST_JSON]");
        }
        String base = args[0].replaceFirst("/$", "");
        String target = args[2];
        String expectedDecision = args[3];
        String digest = args[4];
        if (!target.matches("[01]") || !expectedDecision.matches("act|request_wrist")
                || !digest.matches("[a-f0-9]{64}")) {
            throw new IllegalArgumentException("Invalid target, decision, or checkpoint SHA-256");
        }
        if (args.length == 6 && !expectedDecision.equals("request_wrist")) {
            throw new IllegalArgumentException("A wrist follow-up requires a request_wrist first decision");
        }

        HttpClient client = HttpClient.newBuilder()
            .connectTimeout(Duration.ofSeconds(2)).version(HttpClient.Version.HTTP_1_1).build();
        check(client, base, Path.of(args[1]), target, expectedDecision, digest);
        if (args.length == 6) {
            check(client, base, Path.of(args[5]), target, "act", digest);
        }
    }

    private static void check(
            HttpClient client, String base, Path body, String target, String decision, String digest)
            throws Exception {
        HttpRequest request = HttpRequest.newBuilder(URI.create(base + "/v1/infer"))
            .timeout(Duration.ofSeconds(3))
            .header("Content-Type", "application/json")
            .POST(HttpRequest.BodyPublishers.ofString(Files.readString(body))).build();
        HttpResponse<String> response = client.send(request, HttpResponse.BodyHandlers.ofString());
        String value = response.body();
        String number = "-?\\d+(?:\\.\\d+)?(?:[eE][+-]?\\d+)?";
        String xyz = decision.equals("request_wrist") ? "null"
            : "(?:null|\\[" + number + "," + number + "," + number + "\\])";

        // The small server contract emits these fields in this order as compact JSON.
        String contract = "\\{\"decision\":\"" + decision + "\",\"target\":" + target + ",\"xyz\":"
            + xyz + ",\"checkpoint_sha256\":\"" + digest + "\"\\}";
        if (response.statusCode() != 200
                || !response.headers().firstValue("Content-Type").orElse("").equals("application/json")
                || !Pattern.matches(contract, value)) {
            throw new IllegalStateException("Unexpected response " + response.statusCode() + ": " + value);
        }
        System.out.println("Verified HTTP 200: " + value);
    }
}
