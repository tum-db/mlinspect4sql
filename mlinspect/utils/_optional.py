"""
Optional dependencies. mlinspect must also run where they are missing, e.g., in the browser with Pyodide
(no TensorFlow, no psycopg2, no notebook tooling) or with TensorFlow >= 2.16 (no keras.wrappers).
"""
import ast

try:  # TensorFlow's scikit-learn wrappers (KerasClassifier)
    from tensorflow.keras.wrappers import scikit_learn as keras_sklearn_external  # pylint: disable=no-name-in-module
    from tensorflow.python.keras.wrappers import scikit_learn as keras_sklearn_internal  # pylint: disable=no-name-in-module
    HAS_KERAS_WRAPPERS = True
except ImportError:  # stand-ins: the patches can be defined and applied, but nobody can call them
    HAS_KERAS_WRAPPERS = False

    class _BaseWrapper:  # pylint: disable=too-few-public-methods
        """ Stand-in for tensorflow.python.keras.wrappers.scikit_learn.BaseWrapper """

        def __init__(self, build_fn=None, **sk_params):
            raise ImportError("KerasClassifier requires TensorFlow with keras.wrappers")

    class _KerasClassifier(_BaseWrapper):  # pylint: disable=too-few-public-methods
        """ Stand-in for tensorflow.keras.wrappers.scikit_learn.KerasClassifier """

        def fit(self, x, y, **kwargs):  # pylint: disable=unused-argument
            raise ImportError("KerasClassifier requires TensorFlow with keras.wrappers")

    class _WrapperModule:  # pylint: disable=too-few-public-methods
        BaseWrapper = _BaseWrapper
        KerasClassifier = _KerasClassifier

    keras_sklearn_external = keras_sklearn_internal = _WrapperModule()


try:
    import astor

    def ast_to_source(tree):
        """ Python source of an AST """
        return astor.to_source(tree)
except ImportError:
    def ast_to_source(tree):
        """ Python source of an AST """
        return ast.unparse(tree)


class ParentChildNodeTransformer(ast.NodeTransformer):
    """ Sets node.parents (direct parent first) like astmonkey's ParentChildNodeTransformer, without astmonkey """

    def visit(self, node):
        for child in ast.iter_child_nodes(node):
            child.parents = getattr(child, "parents", []) + [node]
        node.parents = getattr(node, "parents", [])
        node.children = list(ast.iter_child_nodes(node))
        self.generic_visit(node)
        return node


def _fix_gorilla():
    """ gorilla 0.4.0 (its latest release) loads modules with finder.find_loader, which Python 3.12 removed """
    import importlib  # pylint: disable=import-outside-toplevel
    import gorilla  # pylint: disable=import-outside-toplevel

    def _load_module(finder, name):  # pylint: disable=unused-argument
        return importlib.import_module(name)

    gorilla._load_module = _load_module  # pylint: disable=protected-access


_fix_gorilla()
