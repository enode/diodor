import java.nio.charset.StandardCharsets;
import java.util.Base64;
import java.util.Map;
import java.util.TreeMap;
import tlc2.tool.impl.ModelConfig;
import tlc2.util.Vect;
import tlc2.value.impl.StringValue;
import util.SimpleFilenameToStream;

class NativeModelConfig {
    public static void main(String[] args) {
        System.out.println(String.join(",", ModelConfig.ALL_KEYWORDS));
        for (String filename : args) {
            try {
                var config = new ModelConfig(filename, new SimpleFilenameToStream());
                config.parse();
                Object scoped = config.getModOverrides().get("M");
                if (scoped instanceof Map<?, ?> overrides) {
                    scoped = new TreeMap<>(overrides);
                }
                String rawString = "";
                for (int i = 0; i < config.getConstants().size(); i++) {
                    var entry = (Vect<?>) config.getConstants().elementAt(i);
                    if (entry.elementAt(entry.size() - 1) instanceof StringValue string) {
                        rawString = Base64.getEncoder().encodeToString(
                            string.getVal().toString().getBytes(StandardCharsets.UTF_8));
                    }
                }
                System.out.printf(
                    "ok|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s%n",
                    config.getSpec(), config.getInit(), config.getNext(), config.getCheckDeadlock(),
                    config.getInvariants(), config.getConstants(), config.getOverrides().get("X"),
                    scoped, config.getModConstants().get("M"), rawString
                );
            } catch (RuntimeException e) {
                System.out.println("error|" + e.getClass().getSimpleName());
            }
        }
    }
}
