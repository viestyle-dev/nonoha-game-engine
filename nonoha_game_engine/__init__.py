"""nonoha-game-engine: an ECS world as a node, and the delivery of its public state."""

import logging

from nonoha_core.node_registry import NodeRegistry

from .anim import AnimationSystem
from .articulation import ArticulationSystem
from .blood import BloodSystem
from .delivery import DeliveryNode
from .flesh_motion import FleshSystem
from .gaze import GazeSystem
from .inspector import InspectNode
from .pose_bundle import PoseBundleNode
from .presented import PresentedNode
from .query import QueryNode
from .sound import SoundLookupNode, SoundsNode
from .spawn_list import SpawnListNode
from .system_nodes import STANDARD_SYSTEMS
from .touch import RayHitSystem, ViewersSystem
from .water import WaterSystem
from .world_node import SignalsHeartbeatNode, WorldNode
from .write import WriteNode

logger = logging.getLogger(__name__)


def register_nodes(registry: NodeRegistry):
    registry.register_node("World", WorldNode)
    registry.register_node("SignalsHeartbeat", SignalsHeartbeatNode)
    registry.register_node("SpawnList", SpawnListNode)
    for system in (*STANDARD_SYSTEMS, DeliveryNode, QueryNode, WriteNode, InspectNode, SoundsNode, SoundLookupNode,
                   AnimationSystem, PresentedNode, ArticulationSystem, PoseBundleNode, ViewersSystem, RayHitSystem,
                   GazeSystem, WaterSystem, BloodSystem, FleshSystem):
        registry.register_node(system.NODE_TYPE, system)
    logger.info("nonoha-game-engine plugin loaded")
