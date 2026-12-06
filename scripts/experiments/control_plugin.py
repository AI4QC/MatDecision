"""Runtime plugin for additive P2 input controls; existing views stay registered."""
from matdecision.core.registry import REPRESENTATIONS
from phase3_controls.views import RandomCoordinates,GeometryDescriptors
MATDECISION_API_VERSION=1
from phase3_controls.prepared_views import PreparedStructuralView
def view_factory(options,cls,name):
 return PreparedStructuralView(options,name,cls.version) if options.get('prepared_text_cache') else cls()
REPRESENTATIONS.register('geometry_c3_v1',lambda options:view_factory(options,GeometryDescriptors,'geometry_c3_v1'),version=1)
REPRESENTATIONS.register('geometry_random_coordinates_v1',lambda options:PreparedStructuralView(options,'geometry_random_coordinates_v1',RandomCoordinates.version) if options.get('prepared_text_cache') else RandomCoordinates(options.get('seed',20261110)),version=1)
from matdecision.core.registry import GRAPH_BUILDERS
from phase3_controls.graph_cache import MemoizedGraphBuilder
GRAPH_BUILDERS.register('memoized_graph_v1',MemoizedGraphBuilder,version=1)
