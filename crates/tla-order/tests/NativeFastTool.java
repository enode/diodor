import tlc2.TLCGlobals;
import tlc2.tool.impl.FastTool;
import tlc2.util.FP64;
import tlc2.value.RandomEnumerableValues;
import util.ToolIO;

class NativeFastTool {
    public static void main(String[] args) {
        ToolIO.setUserDir(System.getProperty("user.dir"));
        TLCGlobals.setNumWorkers(1);
        TLCGlobals.useView = false;
        RandomEnumerableValues.setSeed(Long.parseLong(args[2]));
        FP64.Init(Integer.parseInt(args[3]));

        var root = new FastTool(args[0], args[1]).getSpecProcessor().getRootModule();
        for (var variable : root.getVariableDecls()) {
            var name = variable.getName();
            System.out.printf("native-slot\t%s\t%d\t%d\t%d%n",
                name, name.getVarLoc(), name.getTok(), name.hashCode());
        }
    }
}
