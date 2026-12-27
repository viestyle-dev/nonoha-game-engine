"""Articulation: the joints of a skinned model as one physical body (MuJoCo), driven toward target rotations and
pushed by forces, integrated together in one solver.

The body (``Body``) is built from a joint table (``skeleton.JointTable``): one rigid body per joint, a capsule from the
joint toward its children, of density 1000 kg/m³. Every joint that has a parent joint is a ball joint with a spring
toward its target rotation and a damper; a root joint is fixed to the entity at its place and turned to its target
rotation (a kinematic body, MuJoCo's mocap), so a motion's turn of the hips turns the body above and below it. A joint with no child joint that no vertex
of the model follows (``JointTable.undrawn``: the end bones of a VRM's chains) has no ball joint: its body is fixed to
its parent's and it keeps its rest rotation (or its constraint's), as its turn is not seen and a light body at the end
of a chain swings far and makes the solver unstable. A joint's spring is given as the natural
frequency and damping ratio of the subtree it carries (``gains``), by its kind: ``humanoid`` (a VRM humanoid bone),
``spring`` (a joint of the model's secondary motion), ``other``. A spring joint also has an armature (MuJoCo's inertia
of the joint itself, not moved by its parent) of the inertia it carries (``ARMATURE``), and its spring is sized for the
two, so its frequency and ratio stay those given: a chain of light bodies (a strand of hair, 20 g a link) hung from a
head that turns fast swings into motions far faster than its own, which steps of 1/60 s cannot follow (they grow
tenfold a step and MuJoCo puts the body back at rest); the armature holds the chain to its own frequency. The chain
then swings half as far for the motion of what carries it. Gravity pulls along the model's -Y (glTF is Y up); a
body feels the part ``gravity`` of it by its kind (MuJoCo's ``gravcomp`` takes the rest away). The default is 0 for
every kind: a spring frequency fit for a joint's inertia lets a small body sag far under its weight, so a body holds
its target pose unless the model's entry asks for its weight. An entity with ``JointGravity`` (another system writes
it: ``water.WaterSystem`` from the water a joint has soaked up) has each joint's body feel the part ``part`` of its
weight more, the sum held to 1, from the tick after it is written: a strand that soaks hangs lower. Its springs and
masses stay as they are.

Rotations are relative to the joint's rest rotation (x, y, z, w): the identity is the rest pose. A row of zeros is
read as the identity, so a target that was never written holds the rest pose.

Types (declared by the node ``Articulation``; a joint table may have up to ``MAX_JOINTS`` joints):

| Type | Marks | Fields |
| --- | --- | --- |
| ``Articulated`` | persist; requires the two below | ``model``: a number of the resource table's list ``models`` |
| ``JointTargets`` | persist | ``rot`` f32[MAX_JOINTS, 4]: the target rotation of each joint |
| ``JointForces`` | command | ``joint`` i16[MAX_FORCES] (-1: none), ``force`` f32[MAX_FORCES, 3]: newtons in the model's frame, on the joint's body, this tick; ``at`` u8[MAX_FORCES] (1: the force acts at ``point``, 0: at the body's center), ``point`` f32[MAX_FORCES, 3]: metres in the model's frame, on the pose the tick starts from (``JointCapsules``) |
| ``JointGrabs`` | (none: written at every tick; ``touch.RayHitSystem`` gives it to every Articulated entity and writes the viewers' grabs) | ``joint`` i16[MAX_GRABS] (-1: none), ``point`` f32[MAX_GRABS, 3]: the point held, metres in the joint's frame; ``to`` f32[MAX_GRABS, 3]: where the finger holding it is, the model's frame |
| ``JointGravity`` | (none: the system that gives it writes it at every tick) | ``part`` f32[MAX_JOINTS]: the part of its weight each joint's body feels on top of its kind's ``gravity`` (0..1; the sum is held to 1) |
| ``JointPose`` | public, persist | ``rot`` f32[MAX_JOINTS, 4]: the rotation of each joint after the tick; ``root`` f32[3]: metres the root joints stand off their rest places, in the model's frame (``ground``; 0 without it); ``count``: the joints of the model |
| ``JointCapsules`` | (given to every Articulated entity) | the touch bodies after the tick (``Body.touch_tip``, ``touch_base``, ``touch_across``, ``touch_thin``, ``touch_radius``): ``a`` f32[MAX_JOINTS, 3] and ``rot`` f32[MAX_JOINTS, 4] (each joint's position and rotation in the model's frame), ``tip`` and ``base`` f32[MAX_JOINTS, 3] (the end and the start of its capsule's line, in the joint's frame; ``base`` 0: the joint), ``across`` f32[MAX_JOINTS, 3] and ``thin`` f32[MAX_JOINTS] (its section is ``thin`` times as thick along the unit ``across`` as it is wide; 1: round), ``radius`` f32[MAX_JOINTS] (its section's half width), ``touch`` u8[MAX_JOINTS] (1: the model's entry lets it be touched and it draws skin, ``Body.touch_body``), ``count``, ``time`` f64 (the world's seconds of the tick the frames are of) |
| ``Dents`` | (given to every Articulated entity) | ``joint`` i16[MAX_DENTS] (-1: none), ``point`` f32[MAX_DENTS, 3] (metres in the joint's frame), ``radius``, ``depth`` (metres; below 0 it bulges), ``speed`` f32[MAX_DENTS], ``pressed`` u8[MAX_DENTS] (1: a press or a grab holds it in this tick): slots 0 to MAX_FORCES - 1 are the forces', the next MAX_GRABS the grabs' |

An entry of ``models`` (``skeleton.model_table``) is ``{"name", "file", "springs": [parts of joint names], "gains":
{kind: [hz, damping ratio]}, "bone_gains": {part of a VRM humanoid bone name: [hz, damping ratio]}, "radii": {kind:
metres}, "gravity": {kind: 0..1}, "touch": [parts of joint names],
"dent": {"radius", "per_newton", "most", "grip", "share", "tip", "hz", "damping"}, "limits": true or {bone: [[lo, hi], [lo, hi], [lo, hi]] or
null}, "contacts": true or [[[parts], [parts]], …], "fit": 0..1, "clearance": metres or null, "ground": [parts of joint
names] or null, "balance": a part of a joint name or null}``; a kind not written takes ``DEFAULT_GAINS``, ``DEFAULT_RADII`` and no gravity. ``touch`` names the joints that
may be touched (a part of the joint's node name or of its VRM humanoid bone name), and a joint a node constraint turns
where the joint it hangs on and its source may be (a twist bone of an arm is the arm's); without it every joint may be.
``dent`` gives the dents (``DEFAULT_DENT``). ``limits`` gives the humanoid joints a person's range (below).
``bone_gains`` gives a humanoid joint whose VRM humanoid bone name has a part of it (the first part written that it has)
that spring instead of its kind's: a finger carries little, so at the body's frequency its hand's swing flings it about
(``{"Thumb": [12, 1], "Index": [12, 1], …}`` holds the fingers to their hand as a person's do).

Limits: with ``limits`` (``joint_limits.read_limits``: true is ``joint_limits.HUMAN``, a dict changes some bones' boxes),
each humanoid joint the solver turns (not a constrained one) is held in its box of degrees about the model's X, Y and Z
at rest: its target is put into the box before it is driven toward it, and after each step of the solver a joint that a
force or its own swing took out of its box is put back on its edge and stops turning further out (the part of its
angular velocity outward, about the axes it was held on, is set to 0), so the pose the node writes has no joint outside
its box. ``Solver.held`` counts the joints put back.

Contacts: with ``contacts``, a body of one group of joints is pushed out of a body of the other group in the same steps
as the springs (MuJoCo's contacts, frictionless), so a target pose or a force that would put an arm into the trunk
leaves it on the trunk's surface. ``contacts`` is true (``HUMAN_CONTACTS``: the arms, hands and fingers against the
hips, spine, chest and thighs) or a list of pairs of groups, each a list of parts of VRM humanoid bone names. A body of
the contacts is a capsule along the joint's body, fitted to the model's skin at rest (``JointTable.skin``: the vertices
that follow a joint most): its radius is the ``fit`` quantile of their distance from its line (the kind's radius when
fewer than ``MIN_SKIN`` follow it). A part ending with ``*`` (``Hand*``) makes its joint's body also take the skin of
the joints below it that no group names, its line drawn on along its own direction as far as that skin reaches (the
``REACH`` quantile): the fingers are held out by their hand's body, as light bodies of their own tap the thigh at each
touch. A pair of bodies that touch already at rest, or a joint and its parent, is not paired. The masses and springs
stay those of ``radii``. A contact pushes as a spring of 0.02 s overdamped (``CONTACT_DAMPING``): critically damped,
an arm a clip holds into the thigh is pushed out and pulled back at its own frequency, tapping it four times a second.

Clearance: with ``contacts``, the targets are also held out of the bodies before the joints are driven toward them, so
an arm is not driven into the trunk and stopped there (each stop jerks it and flings the fingers). A body of a first
group below the top of its chain (``Body.held_bodies``: an arm's lower arm and hand, not the upper arm, whose contacts
are at its own pivot) is held: its chain is the joints of its group from it up (the hand, lower and upper arm). Each
tick the target pose's frames are found in a copy of the model (MuJoCo's kinematics, not stepped), and the distance of
``CLEARANCE_POINTS`` points along each held body's line from the line of each body it is paired with; a point less than
``clearance`` + ``CLEARANCE_BAND`` from touching is pushed out (``clearance_push``: from 0 at the edge of the band,
smoothly, to the whole way to ``clearance`` off), by turning its chain by weighted damped least squares (a point's weight
grows from 0 with its push, ``CLEARANCE_WEIGHT``; ``CLEARANCE_DAMPING``). The turns are carried from step to step (each ``1 / hz`` of the world's time, toward the
targets blended to it, however the world's ticks cut its time: so the same motion holds its limbs the same way), change
at most ``CLEARANCE_SPEED`` radians per second and go back to 0 in ``CLEARANCE_RELAX`` seconds when no longer needed, so
the held targets have no jump: a target found deep in the trunk, where the way out is not clear, is never solved at
once. Going back alone, a turn takes its point the way its target came, through the body, where the push holds it: a
hand whose target swings from before the hips to behind them would stay before them. So a point the turns hold on one
side of a body while its own target (the pose without the turns) lies clear of that body on another side (more than
``AROUND_FROM`` turned about it) is also moved round it toward that side, a share ``dt`` / ``CLEARANCE_RELAX`` of the
arc a tick, and its chain's turns do not go back meanwhile (for ``AROUND_KEEP`` seconds at most: where the pushes of
the bodies about it hold the point against its way round, they would hold it there for good); round the side the top
of its chain is on (the other way would wrap the limb round the body). Which points go round is found where the turns
carried hold them, before any goes back; the pushes, where the turns not kept have gone back. A target in a body is
held out on the side its limb came from, so a grab, which turns the targets, would decide where the limb rests once
let go: while one holds, a second clearance steps the targets as written, and the grab let go, its turns are taken
(``Solver.advance``). MuJoCo's contacts then
push out only what goes deeper than the core of the bodies (``CONTACT_CORE`` of their radius): a force or the drive's
lag, not every touch of a hand on a thigh. ``clearance`` is
metres (default ``DEFAULT_CLEARANCE``); null: the targets are not held, and the contacts are the whole bodies. An upper
arm whose own target is in the chest is held back only by the core.

Forces and dents: a force with ``at`` acts at its point (a torque about the body's center is added). Slot ``k`` of
``JointForces`` presses dent ``k`` at its point's place on the joint (where the pose the tick starts from has the
point, though the joint moves in the tick): while the force acts, the dent's depth is driven toward ``|force| × per_newton``
(at most ``most`` metres, and at most ``share`` of the flesh under the point; ``|force|`` as given where a bone is under
the point, though the joint the skin rides on is light, as a forearm's twist bone: the bone holds the skin up; where
none is, the force that moves the joint, see "Forces on light bodies"), and after it, back to 0, as a spring of ``hz`` and ``damping`` ratio solved in the same steps
as the joints, so a dent sinks, comes back and wobbles a little. Slot ``g`` of ``JointGrabs`` presses dent
``MAX_FORCES + g`` at the point it holds, toward ``grip`` metres while it holds (fingers that hold skin press into it;
the grab itself pushes nothing; at most ``share`` of the flesh too). A dent's radius is ``tip`` (what presses) and
the depth of the flesh under the point, at most ``radius``: where a bone is near the skin it is small and shallow, where
the flesh is deep it is wide and deep. The flesh stops a press: while pressed, a dent is never deeper than ``share`` of
the flesh under its point (the spring's overshoot, and the depth of a press that slides from deep flesh onto thin, stop
there; where the flesh is deep, it still wobbles as before). The flesh's depth is the model's own (``flesh.flesh_depths``: from its vertices
and a person's bones by VRM humanoid bone name), taken at the joint's vertex nearest the point (``Body.flesh_at``); a
joint with no bone under it (a spring: hair, a hem) or no vertices dents as deep and wide as the values give. A dent at
rest with nothing pressing it is let go (joint -1).

Constraints: the joint table's constraints (a VRM's ``VRMC_node_constraint``: roll, aim, rotation; ``joint_constraints``)
give their joints' rotations from the solved pose, in the pose the node writes. A constrained joint's body is driven
toward the rotation its constraint gave in the step before, so the joints hung on it (a sleeve's springs) swing with it;
its target is not read.

Turns: an entity with ``JointTurns`` (``gaze.GazeSystem``) has each joint's turn put on top of its target (target ×
turn, both relative to the rest rotation), after the clip's targets are written, so a gaze turns the head a clip moves.

Clips: an entity with ``Animator`` (``anim``) whose clip has joint tracks gets their rotations as its targets before it
is solved: a joint named by a VRM humanoid bone or by its node name, a turn in the model's frame made relative to the
joint's rest rotation (``model_to_rest``). Joints the clip does not name keep the targets written to them.

Fading: when an entity's ``Animator`` changes its clip or its ``t0``, its targets fade from the clip played before
(which goes on playing at its own time) to the new one over ``fade`` seconds: each joint's rotation is nlerp-ed by a
smoothstep of the time gone, so the body is driven from one motion into the next and not toward a jump. A joint only
the clip before names fades toward the target written to it. A change while fading fades from the clip that was coming
in. 0: at once (only ``max_turn`` limits the jump).

Turning speed: the targets a joint is driven toward turn toward the written ones (clip, turns) at most ``max_turn``
radians per second, from the rest pose, so a clip that changes or a gaze that moves to another viewer does not jerk the
body and fling what hangs on it. 4 rad/s keeps up with a clip's own motion (a wave) and holds the swing of hair to a
few tens of degrees when a clip changes.

Forces on light bodies: a force (``JointForces``) is scaled down so that the torque it gives the joint it pushes, and
each joint above it, holds that joint at most ``max_bend`` radians from its target (the joint's stiffness × the bend).
A touch of 12 N on a strand of hair (10 to 20 g) is otherwise thousands of times its weight: it flings the strand
round, and a harder one makes MuJoCo's acceleration go bad and put the body back at rest. A joint that carries the head
or an arm takes the same push as given. The dent of a press over a bone takes the push as given (see "Forces and
dents"): only the joint's move is scaled.

Unstable steps: when MuJoCo finds a bad acceleration it puts the body back at rest (its time goes back to 0). The
solver counts these (``Solver.resets``) and the node says so each time the count reaches 1, 2, 4, 8, ... (MuJoCo's own
log says it once a run).

Ground: with ``ground`` (the parts of the names of the joints a model stands on, ``["Foot", "Toes"]``), the root joints
are placed each tick so the model stands on its floor: a motion file gives the turns of the joints and not where the
hips are (``motion_files``: rotations only), so with the root held at its rest place a model whose legs bend or sway
hangs from its hips, its feet float, sink and slide. Each ground joint's contact capsule gives two points, its ends
lowered by its radius, and a point's lift is its height above its height at rest (a sole flat on the floor, as at rest,
lifts 0 at every point). The root is put so the lowest lift is 0, and a point within ``GROUND_BAND`` of it bears (its
weight grows from 0 at the band's edge to 1). Which points bear is read from the targets (where the motion puts the
feet, the root at rest): the root moves across the floor so the targets' bearing points stay where they were in the tick
before, and that offset goes back to 0 in ``GROUND_SETTLE`` seconds, so the model does not wander off its entity's place;
its height is the solved feet's, so a sole is on the floor as it is drawn. A foot (a top ground joint whose knee and hip
are driven) that bears ``PLANT_ON`` or more is set down where it is drawn and held there in the solver by a weld to the
floor (MuJoCo's equality, the same steps as the springs): its place across the floor and its heading (its turn about
the vertical) are held as they were when it was set down, its height and its tilt (its turn about the horizontal axes:
onto the toes, onto the heel, onto a side) are the targets', so a motion still rolls a held foot and the weld does not
hold it against its springs (held as drawn, the root's height, which is the solved feet's, crept up while the springs
pressed a held foot's toes into the floor, and lifted the other foot). The root is a kinematic body that moves at once, the legs'
springs follow it a little late, and without the weld the hips drag the feet across the floor in that lag. The weld's
stiffness and damping are written as they are (a time constant of one step, ``PLANT_DAMPING``): MuJoCo makes a time
constant it is given at least two steps, in which a foot still slides, and less than one step is not stable. The legs'
targets are turned to the same place (the knee about its hinge, then the hip: a two-bone IK) and the foot's to the same
heading, so the springs do not pull against the weld. Where the roots twist so far that the ankle would turn the foot
to that heading beyond its range about the vertical (``limits``, less ``ANKLE_YAW_ROOM``), the leg twists about the line
from the hip to the foot by what is beyond, as a person's hip turns: at the range's end the limits and the weld pulled
against each other, and the foot was dragged round. In the tick the roots move, the legs of the held feet are turned about the hips, the knees as they
are (a straight knee would snap to a small change of length), and the feet back at the ankles, so each held foot is
where it was before the roots moved: the weld alone took it back only in the step (Solver._keep_held_feet). A foot whose targets lift it out of the band is let go at once, and its targets go back to the
motion's in ``PLANT_RELEASE`` seconds; where a foot is held follows where the targets put it in ``GROUND_SETTLE``
seconds, at most ``PLANT_REACH`` metres from it. A leg cannot reach a foot held farther from its hip than the leg is
long: where a motion stands on a straight leg and the foot is held off where the targets put it (the roots moved across
the floor, a grab leaned the body), the roots come down so far that each held leg reaches its foot stretched no more
than its targets stretch it or ``PLANT_SLACK`` short of straight, whichever is straighter (``drop``; the roots' height
the solved feet give is without it): otherwise the hips dragged the held foot along with them against the weld. With
``balance`` (a part of the name of a joint high in the body, ``"head"``) as well, the root is tilted about the model's X (forward is +Z) so
that joint leans over the middle of the feet (the top ground joints) as it does at rest: a motion file's lean, taken
from a person of other proportions, is not seen as the model's forward or backward lean. The tilt follows in ``BALANCE_SETTLE`` seconds, so a
motion's quick sway stays and only its lasting lean is taken back, at most ``MAX_BALANCE`` radians, and the top ground
joints (the feet) are turned back by it, so the soles keep their turn to the floor. ``JointPose.root`` carries the offset; a page puts the root joints that far off their
rest places.

Time: the world's ``ctx.dt`` is solved whole in each tick, in equal steps of at most ``1 / hz`` seconds, so the solved
body is the one of the tick's time whatever the world's rate; at most ``max_steps`` steps of ``1 / hz`` are taken in one
tick (the time beyond is dropped, so a stalled world does not pile up steps).
MuJoCo (the package ``mujoco-core``, the extra ``physics``) is imported when the node first runs; without it the node
warns once and does nothing.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, NamedTuple

import numpy as np
from nonoha_core.data_type import PropertyDataType

from . import datafiles
from .anim import Clip, Track, TrackStack, clip_times
from .flesh import flesh_depths
from .joint_constraints import JointConstraint, JointConstraints
from .joint_limits import Box, JointLimits, read_limits
from .skeleton import MODEL_SUFFIXES, JointTable, read_joint_table
from .step import PHASE_UPDATE
from .system_node import SystemNode

MAX_JOINTS = 256
MAX_FORCES = 4
MAX_GRABS = 2
MAX_DENTS = MAX_FORCES + MAX_GRABS  # a dent for each force and each grab
GRAB_REACH = 0.3  # metres a grab's point is drawn toward at most: a finger farther off draws it as from this far
FOLLOW_NEAR = 0.01  # a constrained joint within this part of the model's size of the joint it follows is held on it
GRAB_TURNERS = 5  # joints at most a grab turns toward its finger: the grabbed one and those above it, not a root
GRAB_LIGHT = 0.001  # the share of what the root carries under which a joint with limits (a finger's) is not turned by a
# grab: it keeps its target and the joints above it turn, so a grab of a finger turns what a grab of its hand turns
GRAB_PASSES = 1  # passes of those turns in a tick: each tick goes on from the turns of the tick before
GRAB_GIVE = 0.6  # the part of the way to the finger a pass goes: the ticks' passes reach it
GRAB_EVEN = 0.01  # the damping of a pass's least squares, a share of its matrix's mean diagonal: no turn grows large
# where the joints can hardly move the point
DEFAULT_DENT = {"radius": 0.04, "per_newton": 0.0006, "most": 0.012, "grip": 0.007, "share": 0.5, "tip": 0.008,
                "hz": 4.0, "damping": 0.3}  # m, m/N, m, m, part of the flesh, m, hz, ratio
FLESH_POINTS = 1024  # the most vertices of a joint the flesh under a point is looked up in (every k-th of them)
KINDS = ("humanoid", "spring", "other")
DEFAULT_GAINS = {"humanoid": (4.0, 1.0), "spring": (1.5, 0.3), "other": (3.0, 0.7)}  # hz, damping ratio
DEFAULT_RADII = {"humanoid": 0.035, "spring": 0.008, "other": 0.01}  # metres
ARMATURE = {"humanoid": 0.0, "spring": 1.0, "other": 0.0}  # a joint's armature, as a share of the inertia it carries
LIMBS = ("UpperArm", "LowerArm", "Hand*")  # parts of humanoid bone names; * takes the joints below (the fingers)
TRUNK = ("hips", "spine", "chest", "upperChest", "UpperLeg")
HUMAN_CONTACTS = ((LIMBS, TRUNK),)
DEFAULT_FIT = 0.5  # the quantile of the skin's distance from a contact or touch body's line taken as its radius
MIN_SKIN = 12  # the vertices a joint must follow most for its contact or touch body to be fitted to them
REACH = 0.95  # the quantile of a covering contact body's skin along its line taken as its end
THINNEST = 0.1  # the least share of its width a touch body's section is thick (a strip of hair drawn one face thick)
SECTION_SPREAD = 0.95  # the quantiles (1 - it, it) of the skin across a touch body's line taken as its section's sides
CONTACT_DAMPING = 2.0  # the damping ratio of a contact's push (MuJoCo's solref): at 1 a hand held on a thigh taps it
DEFAULT_CLEARANCE = 0.02  # metres a target pose's paired bodies are held apart (see the module)
CONTACT_CORE = 0.5  # with held targets, the share of a contact body's radius that MuJoCo's contacts push out of
CLEARANCE_BAND = 0.01  # metres either side of the clearance over which the push grows from 0 to the whole depth
CLEARANCE_SPEED = 3.0  # radians per second a joint's turn out of a body may change
CLEARANCE_RELAX = 0.5  # seconds in which a turn no longer needed goes back to 0
CLEARANCE_POINTS = 5  # the points along a held body's line whose distances from the other body's line are held
CLEARANCE_DAMPING = 0.05  # metres: the damping of the least squares turning them (no large turn near a singular arm)
CLEARANCE_WEIGHT = 0.002  # metres of push at which a point's weight in the least squares is half
AROUND_FROM = (60.0, 90.0)  # degrees about a body between a held point and its target over which it is moved around
AROUND_KEEP = 2.0  # seconds a turn may be kept while its point goes round before it goes back again (CLEARANCE_RELAX)
GROUND_BAND = 0.02  # metres above the lowest ground point within which a point bears (see the module)
GROUND_SETTLE = 10.0  # seconds in which the root's offset across the floor goes back to 0
PLANT_ON = 0.5  # the bearing weight (GROUND_BAND) at which a foot is set down and held where it is
PLANT_RELEASE = 0.15  # seconds in which a foot lifted out of GROUND_BAND is let go to where the targets put it
PLANT_REACH = 0.08  # metres at most a held foot is from where the targets put it
PLANT_SLACK = 0.0015  # metres short of straight a held leg is stretched to at most, or as far as its targets stretch it
ANKLE_YAW_ROOM = np.radians(5.0)  # the radians a held foot's ankle is kept inside its range about the vertical (limits):
# the solved ankle lags its target as the roots twist (2.5 degrees in the motion bench), and at the range's end it drags
# the held foot round
PLANT_DAMPING = 1.0  # the damping ratio of the weld holding a foot where it was set down, its time constant the step
BALANCE_SETTLE = 1.0  # seconds in which the balance tilt follows the lean of the balanced joint
MAX_BALANCE = np.radians(10.0)  # the most radians the balance tilts the root
DENSITY = 1000.0  # kg/m³
CONJUGATE = np.array([-1.0, -1.0, -1.0, 1.0])  # times a unit rotation (x, y, z, w): its inverse
GRAVITY = (0.0, -9.81, 0.0)
XYZW_TO_WXYZ = [3, 0, 1, 2]
WXYZ_TO_XYZW = [1, 2, 3, 0]

ARTICULATED = {"persist": True, "requires": ["JointTargets", "JointPose"],
               "fields": {"model": {"dtype": "u16", "names": "models"}}}
JOINT_TARGETS = {"persist": True, "fields": {"rot": {"dtype": "f32", "shape": [MAX_JOINTS, 4]}}}
JOINT_FORCES = {"command": True,
                "fields": {"joint": {"dtype": "i16", "shape": [MAX_FORCES], "default": [-1] * MAX_FORCES},
                           "force": {"dtype": "f32", "shape": [MAX_FORCES, 3]},
                           "at": {"dtype": "u8", "shape": [MAX_FORCES]},
                           "point": {"dtype": "f32", "shape": [MAX_FORCES, 3]}}}
JOINT_GRABS = {"fields": {"joint": {"dtype": "i16", "shape": [MAX_GRABS], "default": [-1] * MAX_GRABS},
                          "point": {"dtype": "f32", "shape": [MAX_GRABS, 3]}, "to": {"dtype": "f32", "shape": [MAX_GRABS, 3]}}}
JOINT_GRAVITY = {"fields": {"part": {"dtype": "f32", "shape": [MAX_JOINTS]}}}
JOINT_CAPSULES = {"fields": {"a": {"dtype": "f32", "shape": [MAX_JOINTS, 3]}, "rot": {"dtype": "f32", "shape": [MAX_JOINTS, 4]},
                             "tip": {"dtype": "f32", "shape": [MAX_JOINTS, 3]},
                             "base": {"dtype": "f32", "shape": [MAX_JOINTS, 3]},
                             "across": {"dtype": "f32", "shape": [MAX_JOINTS, 3]},
                             "thin": {"dtype": "f32", "shape": [MAX_JOINTS], "default": [1.0] * MAX_JOINTS},
                             "radius": {"dtype": "f32", "shape": [MAX_JOINTS]}, "touch": {"dtype": "u8", "shape": [MAX_JOINTS]},
                             "count": {"dtype": "u16"}, "time": {"dtype": "f64"}}}
DENTS = {"fields": {"joint": {"dtype": "i16", "shape": [MAX_DENTS], "default": [-1] * MAX_DENTS},
                    "point": {"dtype": "f32", "shape": [MAX_DENTS, 3]}, "radius": {"dtype": "f32", "shape": [MAX_DENTS]},
                    "depth": {"dtype": "f32", "shape": [MAX_DENTS]}, "speed": {"dtype": "f32", "shape": [MAX_DENTS]},
                    "pressed": {"dtype": "u8", "shape": [MAX_DENTS]}}}
JOINT_POSE = {"public": True, "persist": True, "fields": {"rot": {"dtype": "f32", "shape": [MAX_JOINTS, 4]},
                                                          "root": {"dtype": "f32", "shape": [3]}, "count": {"dtype": "u16"}}}


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = np.moveaxis(a, -1, 0)
    bx, by, bz, bw = np.moveaxis(b, -1, 0)
    return np.stack([aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw,
                     aw * bw - ax * bx - ay * by - az * bz], axis=-1)


def blend_rotations(a: np.ndarray, b: np.ndarray, w: float) -> np.ndarray:
    """The unit rotations (n × 4) a fraction ``w`` of the way from ``a`` to ``b`` (nlerp along the shorter arc)."""
    b = np.where(np.sum(a * b, axis=-1, keepdims=True) < 0.0, -b, b)
    q = a * (1.0 - w) + b * w
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def turn_toward(current: np.ndarray, goal: np.ndarray, most: float) -> np.ndarray:
    """Each rotation of ``current`` (n × 4, x y z w) turned toward the same row of ``goal`` by at most ``most`` radians,
    the short way. The rows within ``most`` of their goal (most of them, most ticks) take it as it is."""
    out = goal.copy()
    if most >= np.pi:
        return out  # no two rotations are further apart
    far = np.abs(np.einsum("ij,ij->i", current, goal)) < np.cos(0.5 * most)  # |dot| is the cosine of half the angle
    if not far.any():
        return out
    start = current[far]
    turn = quat_mul(goal[far], start * CONJUGATE)  # goal = turn × current
    axis = turn[:, :3] / np.maximum(np.linalg.norm(turn[:, :3], axis=1, keepdims=True), 1e-12)
    axis[turn[:, 3] < 0.0] *= -1.0  # the short way
    step = np.concatenate([axis * np.sin(0.5 * most), np.full((len(start), 1), np.cos(0.5 * most))], axis=1)
    out[far] = unit_rotations(quat_mul(step, start))
    return out


def quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """``v`` (…, 3) turned by the unit rotations ``q`` (…, 4; x, y, z, w): v + w t + u × t, t = 2 u × v. The cross
    products are written out (the same arithmetic as ``np.cross``, so the same bits, without its axis handling: 2 to 3
    times faster on one vector or a model's joints); one vector of float64 by one rotation is turned in Python's floats
    (the same arithmetic in the same order, so the same bits, without numpy's cost for each step: 3 times faster)."""
    if q.ndim == 1 and v.ndim == 1 and q.dtype == np.float64 and v.dtype == np.float64:
        (ux, uy, uz, w), (vx, vy, vz) = q.tolist(), v.tolist()
        tx, ty, tz = 2.0 * (uy * vz - uz * vy), 2.0 * (uz * vx - ux * vz), 2.0 * (ux * vy - uy * vx)
        return np.array([vx + w * tx + (uy * tz - uz * ty), vy + w * ty + (uz * tx - ux * tz),
                         vz + w * tz + (ux * ty - uy * tx)])
    ux, uy, uz, w = q[..., 0:1], q[..., 1:2], q[..., 2:3], q[..., 3:4]
    vx, vy, vz = v[..., 0:1], v[..., 1:2], v[..., 2:3]
    tx, ty, tz = 2.0 * (uy * vz - uz * vy), 2.0 * (uz * vx - ux * vz), 2.0 * (ux * vy - uy * vx)
    t = np.concatenate([tx, ty, tz], axis=-1)
    return v + w * t + np.concatenate([uy * tz - uz * ty, uz * tx - ux * tz, ux * ty - uy * tx], axis=-1)


def model_to_rest(rest_world: np.ndarray, q: np.ndarray) -> np.ndarray:
    """A joint's rotation relative to its rest rotation, from ``q``, a turn in the model's frame of the joint at rest
    (``rest_world``: its rest rotation in the model's frame): W⁻¹ q W."""
    inverse = rest_world * CONJUGATE
    return quat_mul(quat_mul(inverse, q), rest_world)


def unit_rotations(q: np.ndarray) -> np.ndarray:
    """``q`` (…, 4) made unit length; a row of zeros (or one too small to have a direction) is the identity."""
    q = np.asarray(q, dtype=np.float64)
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    return np.where(norm > 1e-6, q / np.maximum(norm, 1e-6), np.array([0.0, 0.0, 0.0, 1.0]))


def _pair(value, what: str) -> tuple[float, float]:
    if not (isinstance(value, list) and len(value) == 2
            and all(isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0 for v in value)):
        raise ValueError(f"{what} must be [hz, damping ratio], both above 0")
    return float(value[0]), float(value[1])


def _part(value, what: str) -> float:
    if not (isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value <= 1):
        raise ValueError(f"{what} must be a number from 0 to 1")
    return float(value)


def segment_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The distance of each point of ``p`` (count × 3) from the segment ``a``–``b``."""
    along = b - a
    size = float(along @ along)
    t = np.zeros(len(p)) if size < 1e-12 else np.clip((p - a) @ along / size, 0.0, 1.0)
    return np.linalg.norm(p - (a + t[:, None] * along), axis=1)


def fitted_radius(points: np.ndarray, tip: np.ndarray, fit: float) -> float:
    """The radius of a capsule from a joint to ``tip`` (its frame) fitted to ``points`` (its frame, count × 3): the
    ``fit`` quantile of their distance from its line."""
    return max(float(np.quantile(segment_distance(points, np.zeros(3), tip), fit)), 1e-3)


def fitted_section(points: np.ndarray, tip: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    """The section of a touch body along a joint's line toward ``tip`` (its frame), fitted to ``points`` (its frame,
    count × 3), as (middle, across, thin, wide): between their sides across the line (the ``1 - SECTION_SPREAD`` and
    ``SECTION_SPREAD`` quantiles of their offsets the way they spread least and the way they spread most), its middle
    midway (a strip of hair hangs to one side of its bone, a head is fuller behind its bone than before it), ``across``
    the unit direction they spread least, ``wide`` half the distance between their sides the other way and ``thin`` the
    share of that the section is thick ``across`` (``THINNEST`` to 1; 1 a round section): the ellipse between the sides.
    Fewer than 3 points or no line: a round section on the line, ``wide`` 0."""
    size = float(np.linalg.norm(tip))
    if size < 1e-6 or len(points) < 3:
        return np.zeros(3), np.array([1.0, 0.0, 0.0]), 1.0, 0.0
    axis = tip / size
    side = np.cross(axis, np.array([1.0, 0.0, 0.0]) if abs(float(axis[0])) < 0.9 else np.array([0.0, 1.0, 0.0]))
    side /= float(np.linalg.norm(side))
    other = np.cross(axis, side)
    flat = np.stack([points @ side, points @ other], axis=1)  # their offsets across the line
    spread = flat - flat.mean(axis=0)
    _, turns = np.linalg.eigh(spread.T @ spread)  # ascending: the first column is the way they spread least
    ways = flat @ turns  # their offsets the least and the most spread ways
    low, high = np.quantile(ways, 1.0 - SECTION_SPREAD, axis=0), np.quantile(ways, SECTION_SPREAD, axis=0)
    middle = turns @ (0.5 * (low + high))
    across = turns[0, 0] * side + turns[1, 0] * other
    thick, wide = (0.5 * (high - low)).tolist()
    thin = min(max(thick / wide, THINNEST), 1.0) if wide > 1e-6 else 1.0
    return middle[0] * side + middle[1] * other, across, thin, wide


def section_round(points: np.ndarray, base: np.ndarray, across: np.ndarray,
                  thin: float | np.ndarray) -> np.ndarray:
    """``points`` (count × 3, or one point) from ``base``, stretched ``1 / thin`` times along ``across`` (one section
    for them all, or ``base``, ``across`` n × 3 and ``thin`` n, a section for each of n points): a section fitted by
    ``fitted_section`` is round there, so its body is a capsule from 0."""
    rel = points - base
    return rel + (np.sum(rel * across, axis=-1) * (1.0 / thin - 1.0))[..., None] * across


def fitted_touch_body(points: np.ndarray, tip: np.ndarray, fit: float) \
        -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """A touch body along a joint's line toward ``tip`` (its frame) fitted to ``points`` (its frame, count × 3), as
    (base, end, across, thin, radius): its section between their sides (``fitted_section``: the radius is its half
    width, so a strip of hair is covered to its edges and a limb to its skin) and, where that is stretched round
    (``section_round``), the span of its line, from where its round start covers the ``1 - REACH`` quantile of those
    within its radius along the line to where its round end covers the ``REACH`` quantile (the others it does not
    cover at any length), the end no further than ``tip``. A point on its line needs the line to end a radius short of
    it, one at the radius to end at it: a tapered tip (of hair) ends a radius short of the farthest vertex, a blunt end
    as far as it; the skin of a twist bone that lies along its limb behind it is covered where it is, not by a ball
    about the joint as wide as its farthest vertex; skin about one point is a ball there (the two ends met midway). No
    line: a ball at the joint, its radius the ``fit`` quantile of their distances from it."""
    middle, across, thin, wide = fitted_section(points, tip)
    size = float(np.linalg.norm(tip))
    if size < 1e-6 or wide <= 1e-6:
        return middle, middle + tip, across, thin, fitted_radius(points, tip, fit)
    axis = tip / size
    radius = max(wide, 1e-3)
    round_ = section_round(points, middle, across, thin)
    along = round_ @ axis
    off = np.linalg.norm(round_ - np.outer(along, axis), axis=1)
    within = off <= radius
    if within.any():
        along, off = along[within], off[within]
    rise = np.sqrt(np.maximum(radius * radius - off * off, 0.0))
    last = min(float(np.quantile(along - rise, REACH)), size)
    first = float(np.quantile(along + rise, 1.0 - REACH))
    if first > last:  # about one point: a ball midway
        first = last = min(0.5 * (first + last), size)
    return middle + axis * first, middle + axis * last, across, thin, radius


def capsules_apart(a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray) -> float:
    """The distance between the segments ``a0``–``a1`` and ``b0``–``b1`` (each sampled at 17 points, so within a
    sixteenth of the longer)."""
    t = np.linspace(0.0, 1.0, 17)[:, None]
    return float(min(segment_distance(a0 + t * (a1 - a0), b0, b1).min(),
                     segment_distance(b0 + t * (b1 - b0), a0, a1).min()))


def kept_while_round(rounding: np.ndarray, kept_for: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """How much of each clearance turn is kept this tick (0..1; it does not go back to 0 by that share) while its point
    goes round a body (``rounding``: the share it goes round, 0 not), and the seconds each has been kept (``kept_for``,
    the tick before) after this tick: whole until it has been kept ``AROUND_KEEP`` seconds, then less to none in
    ``CLEARANCE_RELAX`` more; the seconds count down as fast while it does not go round (at most
    ``AROUND_KEEP`` + ``CLEARANCE_RELAX``, so one held long is kept again as soon)."""
    kept = rounding * np.minimum(np.maximum(1.0 - (kept_for - AROUND_KEEP) / CLEARANCE_RELAX, 0.0), 1.0)
    counted = np.where(rounding > 0.0, kept_for + dt, np.maximum(kept_for - dt, 0.0))
    return kept, np.minimum(counted, AROUND_KEEP + CLEARANCE_RELAX)


def rotation_of(v: np.ndarray) -> np.ndarray:
    """The unit rotations (n × 4, x y z w) of rotation vectors ``v`` (n × 3, radians about their direction)."""
    angle = np.linalg.norm(v, axis=1, keepdims=True)
    scale = np.where(angle > 1e-12, np.sin(0.5 * angle) / np.maximum(angle, 1e-12), 0.5)
    return np.concatenate([v * scale, np.cos(0.5 * angle)], axis=1)


# a ⊗ b as a matrix of a's parts acting on b (x y z w): (a[:, PRODUCT_PARTS] * PRODUCT_SIGNS) @ b
PRODUCT_PARTS = np.array([[3, 2, 1, 0], [2, 3, 0, 1], [1, 0, 3, 2], [0, 1, 2, 3]])
PRODUCT_SIGNS = np.array([[1.0, -1.0, 1.0, 1.0], [1.0, 1.0, -1.0, 1.0], [-1.0, 1.0, 1.0, 1.0], [-1.0, -1.0, -1.0, 1.0]])


def turned_by(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """The unit rotations ``q`` (n × 4) each turned by a rotation vector of ``v`` (n × 3, radians, in its own frame):
    q ⊗ rotation_of(v), in a few numpy steps (for the few joints of ``Clearance``, called every tick)."""
    angle = np.sqrt(np.einsum("ni,ni->n", v, v))
    turn = np.empty((len(v), 4))
    turn[:, :3] = v * (0.5 * np.sinc(angle / (2.0 * np.pi)))[:, None]  # sin(angle / 2) / angle, 1/2 at 0
    turn[:, 3] = np.cos(0.5 * angle)
    return ((q[:, PRODUCT_PARTS] * PRODUCT_SIGNS) @ turn[:, :, None])[:, :, 0]


# [d]× of each row d (n × 3) as d[:, SKEW_PARTS] * SKEW_SIGNS: a row a @ [d]× is a × d
SKEW_PARTS = np.array([[0, 2, 1], [2, 0, 0], [1, 0, 0]])
SKEW_SIGNS = np.array([[0.0, -1.0, 1.0], [1.0, 0.0, -1.0], [-1.0, 1.0, 0.0]])


def clearance_push(apart: np.ndarray, clearance: float, band: float) -> np.ndarray:
    """How far (metres) to move bodies ``apart`` metres apart (below 0: one in the other) away from each other: 0 from
    ``clearance`` + ``band`` on, growing as a parabola to the whole way to ``clearance`` at ``clearance`` − ``band``
    and below; continuous with its slope, so a target moving into a body is held on without a jump."""
    into = clearance + band - apart  # how far within the band's outer edge
    within = np.minimum(np.maximum(into, 0.0), 2.0 * band)
    return within * within / (4.0 * band) + np.maximum(into - 2.0 * band, 0.0)


def _contacts(value) -> tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] | None:
    if value is None or value is False:
        return None
    if value is True:
        return HUMAN_CONTACTS
    if isinstance(value, list) and all(
            isinstance(pair, list) and len(pair) == 2
            and all(isinstance(group, list) and group and all(isinstance(s, str) and s for s in group)
                    for group in pair) for pair in value):
        return tuple((tuple(a), tuple(b)) for a, b in value)
    raise ValueError("'contacts' must be true, false or a list of pairs of lists of parts of humanoid bone names")


def _clearance(entry: dict) -> float | None:
    if "clearance" not in entry:
        return DEFAULT_CLEARANCE
    value = entry["clearance"]
    if value is None:
        return None
    if not (isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0):
        raise ValueError("'clearance' must be metres (0 or more) or null")
    return float(value)


def _positive(value, what: str) -> float:
    if not (isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0):
        raise ValueError(f"{what} must be a number above 0")
    return float(value)


@dataclass(frozen=True)
class BodyValues:
    """What a ``models`` entry gives the body: the parts of the spring joints' names; the gains, radii and the part of
    gravity felt, by kind."""

    springs: tuple[str, ...]
    gains: dict[str, tuple[float, float]]
    radii: dict[str, float]
    gravity: dict[str, float]
    touch: tuple[str, ...] | None = None  # parts of the names of the joints that may be touched; None: every joint
    dent: tuple[tuple[str, float], ...] = tuple(DEFAULT_DENT.items())
    limits: tuple[tuple[str, Box], ...] | None = None  # the humanoid bones' boxes (joint_limits); None: no limits
    bone_gains: tuple[tuple[str, tuple[float, float]], ...] = ()  # parts of humanoid bone names -> [hz, damping ratio]
    contacts: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] | None = None  # pairs of groups; None: no contacts
    fit: float = DEFAULT_FIT
    clearance: float | None = DEFAULT_CLEARANCE  # metres a target's paired bodies are held apart; None: not held
    ground: tuple[str, ...] = ()  # parts of the names of the joints the model stands on; (): the root is held in place
    balance: str | None = None  # a part of the name of the joint the root is tilted to keep over the feet; None: not

    @classmethod
    def read(cls, entry: dict) -> BodyValues:
        """The values of an entry (ValueError names what is wrong)."""
        springs, touch = entry.get("springs", []), entry.get("touch")
        if not all(isinstance(names, list) and all(isinstance(s, str) and s for s in names)
                   for names in (springs, [] if touch is None else touch)):
            raise ValueError("'springs' and 'touch' must be lists of names")
        dent = entry.get("dent", {})
        if not (isinstance(dent, dict) and not set(dent) - set(DEFAULT_DENT)):
            raise ValueError(f"'dent' is a dict of {', '.join(DEFAULT_DENT)}")
        gains, radii, gravity = entry.get("gains", {}), entry.get("radii", {}), entry.get("gravity", {})
        if not all(isinstance(d, dict) and not set(d) - set(KINDS) for d in (gains, radii, gravity)):
            raise ValueError(f"'gains', 'radii' and 'gravity' are dicts of the kinds {', '.join(KINDS)}")
        bone_gains = entry.get("bone_gains", {})
        ground, balance = entry.get("ground") or [], entry.get("balance")
        if not (isinstance(ground, list) and all(isinstance(s, str) and s for s in ground)):
            raise ValueError("'ground' must be a list of names or null")
        if not (balance is None or (isinstance(balance, str) and balance and ground)):
            raise ValueError("'balance' is a part of a joint's name or null, and needs 'ground'")
        if not (isinstance(bone_gains, dict) and all(isinstance(part, str) and part for part in bone_gains)):
            raise ValueError("'bone_gains' is a dict of parts of humanoid bone names to [hz, damping ratio]")
        return cls(tuple(springs),
                   {k: _pair(gains[k], f"gains.{k}") if k in gains else DEFAULT_GAINS[k] for k in KINDS},
                   {k: _positive(radii[k], f"radii.{k}") if k in radii else DEFAULT_RADII[k] for k in KINDS},
                   {k: _part(gravity[k], f"gravity.{k}") if k in gravity else 0.0 for k in KINDS},
                   None if touch is None else tuple(touch),
                   tuple((k, _positive(dent[k], f"dent.{k}") if k in dent else v) for k, v in DEFAULT_DENT.items()),
                   None if (limits := read_limits(entry.get("limits"))) is None else tuple(limits.items()),
                   tuple((part, _pair(gain, f"bone_gains.{part}")) for part, gain in bone_gains.items()),
                   _contacts(entry.get("contacts")),
                   _part(entry["fit"], "fit") if "fit" in entry else DEFAULT_FIT,
                   _clearance(entry), tuple(ground), balance)


def swung_by(constraints: Sequence[JointConstraint], parents: Sequence[int], places: np.ndarray,
             near: float) -> np.ndarray:
    """The joint whose turn swings each joint (n): the joint itself, or, for one a node constraint swings, the joint it
    follows. An aim points its joint at its source, so the joint swings with the source's parent (a sleeve aimed at
    the elbow swings with the upper arm); a rotation takes its source's turn; a roll only twists its joint about its
    axis, so a joint under a roll is swung by what swings the roll's parent (a twist bone hung on a shoulder's aim
    swings with the upper arm). A joint whose rolls lead to a joint the constraints do not turn is its own: the joints
    above it swing it. A source a constraint turns is followed to the joint that turns it. The aim or the rotation must
    be within ``near`` of the joint it follows (``places``: the joints' rest places, n × 3): a point held fixed in
    that joint's frame then moves as the constrained joint moves it (a VRM's sleeve and shoulder aims sit on the upper
    arm); about another place, the constrained joint swings about its own and the point held so does not (on a test
    arm whose aim sat 5 cm before the upper arm, a point near the aim drew the upper arm 150° round): it is its own."""
    by_joint = {c.joint: c for c in constraints}
    out = np.arange(len(parents), dtype=np.int64)
    for joint in by_joint:
        at, seen, swung, apart = joint, set[int](), joint, 0.0
        while at in by_joint and at not in seen:
            seen.add(at)
            c = by_joint[at]
            if c.kind == "roll":
                at = parents[at]
            else:
                follows = parents[c.source] if c.kind == "aim" else c.source
                apart = max(apart, float(np.linalg.norm(places[at] - places[follows]))) if follows >= 0 else np.inf
                swung = at = follows
        if at not in seen and at >= 0 and apart <= near:  # not a loop of constraints, nor an aim at a root
            out[joint] = swung
    return out


class Body:
    """The arrays of a joint table and the bodies, masses and spring gains built from it."""

    def __init__(self, table: JointTable, values: BodyValues):
        n = self.size = len(table)
        self.parents = np.array(table.parents, dtype=np.int64)
        self.offsets = np.array(table.offsets, dtype=np.float64).reshape(n, 3)
        self.rest = unit_rotations(np.array(table.rotations, dtype=np.float64).reshape(n, 4))
        kind = np.full(n, 2)
        kind[list(table.humanoid.values())] = 0
        kind[list(table.springs)] = 1
        self.kind = kind
        self.gravity = np.array([values.gravity[KINDS[k]] for k in kind])  # the part of its weight a body feels
        self.joint_of = {**{name: i for i, name in enumerate(table.names)}, **table.humanoid}  # a name -> its joint
        bone_of = {joint: bone for bone, joint in table.humanoid.items()}
        self.touch = np.array([values.touch is None or any(part in table.names[i] or part in bone_of.get(i, "")
                                                           for part in values.touch) for i in range(n)])
        # a joint a node constraint turns is a part of the limb it sits in: it may be touched where the joint it hangs
        # on and the one it follows (its source) may (a VRM's twist bone at the back of an elbow, J_Roll_L_Elbow, is
        # named for neither arm; hung on the upper arm and following the forearm, its skin is the arm's, and it stopped
        # a line there). An aim on the hips toward a shin stays as its name gives. Parents first, as the table is
        for c in sorted(table.constraints, key=lambda c: c.joint):
            up = table.parents[c.joint]
            if up >= 0 and self.touch[up] and self.touch[c.source]:
                self.touch[c.joint] = True
        self.dent = dict(values.dent)
        self.roots = np.flatnonzero(self.parents < 0)
        named = [any(part in table.names[i] or part in bone_of.get(i, "") for part in values.ground) for i in range(n)]
        self.ground = np.flatnonzero(np.array(named, dtype=bool)) if values.ground else np.zeros(0, dtype=np.int64)
        tops = [i for i in self.ground.tolist() if self.parents[i] >= 0 and self.parents[i] not in set(self.ground.tolist())]
        self.ground_tops = np.array(tops, dtype=np.int64)  # the ground joints whose parent is not one (the feet)
        balanced = [i for i in range(n) if values.balance is not None
                    and (values.balance in table.names[i] or values.balance in bone_of.get(i, ""))]
        if values.balance is not None and not balanced:
            raise ValueError(f"'balance' names no joint of the model: {values.balance!r}")
        self.balance = balanced[0] if balanced else -1  # the joint kept over the feet (Ground); -1: none
        parent_of_some = np.zeros(n, dtype=bool)
        parent_of_some[self.parents[self.parents >= 0]] = True
        undrawn = np.zeros(n, dtype=bool)
        undrawn[list(table.undrawn)] = True
        self.jointed = (self.parents >= 0) & ~(undrawn & ~parent_of_some)  # has a ball joint (see the module)
        self.moving = np.flatnonzero(self.jointed)
        self.constraints = JointConstraints(table.constraints, table.parents, table.offsets, table.rotations)
        self.constrained = np.array(self.constraints.joints, dtype=np.int64)
        rest_places = self.frames()[0]
        size = float(np.linalg.norm(rest_places.max(axis=0) - rest_places.min(axis=0))) if n else 0.0
        self.follows = swung_by(self.constraints.constraints, table.parents, rest_places, FOLLOW_NEAR * size)

        # a joint's body runs from the joint to the mean of its children (a tip: on along its own offset, half as long)
        tip = np.zeros((n, 3))
        for i in range(n):
            children = np.flatnonzero(self.parents == i)
            if len(children):
                tip[i] = self.offsets[children].mean(axis=0)
            else:
                along = self.offsets[i] if self.parents[i] >= 0 else np.array([0.0, 0.1, 0.0])
                size = float(np.linalg.norm(along))
                tip[i] = quat_rotate(self.rest[i] * CONJUGATE, along) / max(size, 1e-9) \
                    * max(0.5 * size, 0.01)
        length = np.maximum(np.linalg.norm(tip, axis=1), 0.01)
        radius = np.array([values.radii[KINDS[k]] for k in kind])
        self.tip, self.radius = tip, radius  # each body's capsule: from its joint to tip (the joint's frame), its radius
        self.mass = DENSITY * np.pi * radius**2 * (length + 4.0 / 3.0 * radius)
        self.com = 0.5 * tip  # in the joint's frame
        self.inertia = self.mass * (length**2 / 12.0 + radius**2 / 4.0)  # about the body's own center

        # the inertia each joint carries: its subtree's bodies about the joint, at rest
        positions, rotations = self.frames()
        self.rest_world = rotations  # each joint's rest rotation in the model's frame
        skin = [table.skin[i] if i < len(table.skin) else np.zeros((0, 3)) for i in range(n)]
        depths = flesh_depths([positions[i] + quat_rotate(rotations[i], skin[i]) if len(skin[i]) else skin[i]
                               for i in range(n)], positions, table.parents, table.humanoid, table.springs)
        every = [max(1, -(-len(skin[i]) // FLESH_POINTS)) for i in range(n)]
        # each joint's vertices (every k-th, its frame at rest) and the depth of the flesh under them (flesh_at)
        self.flesh_skin = tuple(skin[i][::every[i]] for i in range(n))
        self.flesh_depth = tuple(depths[i][::every[i]] for i in range(n))
        self.humanoid = dict(table.humanoid)
        self.limits = None if values.limits is None else self.limits_of(dict(values.limits))
        centers = positions + quat_rotate(rotations, self.com)
        subtree = np.eye(n)  # subtree[a, b] is 1 when body b moves with joint a
        for i in range(n - 1, -1, -1):  # children come after parents, so a subtree is summed before its root
            if self.parents[i] >= 0:
                subtree[self.parents[i]] += subtree[i]
        arm = centers[None, :, :] - positions[:, None, :]
        carried = subtree @ self.inertia + (subtree * np.einsum("abk,abk->ab", arm, arm)) @ self.mass
        gains = np.array([values.gains[KINDS[k]] for k in kind]).reshape(n, 2)  # hz, damping ratio
        for bone, joint in table.humanoid.items():
            gain = next((g for part, g in values.bone_gains if part in bone), None)
            if gain is not None:
                gains[joint] = gain
        self.carried = carried  # kg·m²: the inertia each joint carries at rest (what a grab weighs a turn by)
        self.armature = np.array([ARMATURE[KINDS[k]] for k in kind]) * carried  # kg·m², MuJoCo's joint armature
        driven = carried + self.armature  # the inertia the spring moves, for which its frequency and ratio are given
        omega = 2.0 * np.pi * gains[:, 0]
        ratio = gains[:, 1]
        self.kp = driven * omega**2
        self.kd = 2.0 * ratio * driven * omega
        self.contact_radius = radius.copy()  # each joint's contact body: its capsule's radius, fitted to the skin
        self.contact_tip = tip.copy()  # and its end (the joint's frame)
        self.contact_pairs: tuple[tuple[int, int], ...] = ()  # the pairs of joints whose bodies push each other out
        self.contact_chains: dict[int, tuple[int, ...]] = {}  # a body of a first group -> the joints turning it out
        self.held_bodies: set[int] = set()  # the bodies whose targets are held out: below the top of their chain
        self.clearance = values.clearance
        self.contact_fitted: set[int] = set()  # the joints whose contact body is fitted to the skin
        if values.contacts is not None:
            self._pair_contacts(table, values.contacts, values.fit, positions, rotations)
        # each joint's touch body (what ``touch.RayHitSystem`` tests, in ``JointCapsules``): its contact body where
        # that is fitted to the skin (a hand's covers its fingers), else a capsule along its body fitted to the
        # vertices it follows most (``fitted_touch_body``: its line through the middle of their section and the
        # section as flat as theirs, so a strip of hair beside its bone is not touched where a sleeve is drawn next to
        # it; its radius, and its line from where they begin to where they end, so a tapered tip of hair is not
        # touched a radius past where it is drawn, nor a forearm a ball's width beside it), else its body; a touch is
        # then taken on the drawn skin, where a dent shows. An end
        # of a chain no vertex follows (``JointTable.undrawn`` with no child: the end bone of hair or cloth, its body
        # past the drawn tip) draws nothing where its body is: it has no touch body, so a line neither touches it nor
        # is stopped by it, and what is drawn in front is what is touched (``touch_body``: the joints a line may
        # touch). An undrawn joint between others keeps its body (the skin of the joints about it is drawn there)
        self.touch_tip, self.touch_radius = self.contact_tip.copy(), self.contact_radius.copy()
        self.touch_base = np.zeros((n, 3))  # where each touch body's line begins (the joint's frame; 0: the joint)
        self.touch_across = np.tile(np.array([1.0, 0.0, 0.0]), (n, 1))  # the way across it its section is thinnest
        self.touch_thin = np.ones(n)  # how thick its section is that way, as a share of its radius (1: round)
        for i in np.flatnonzero(self.touch).tolist():
            if i not in self.contact_fitted and i < len(table.skin) and len(table.skin[i]) >= MIN_SKIN:
                self.touch_base[i], self.touch_tip[i], self.touch_across[i], self.touch_thin[i], \
                    self.touch_radius[i] = fitted_touch_body(table.skin[i], self.tip[i], values.fit)
        bare = undrawn & ~parent_of_some
        bare[list(self.contact_fitted)] = False  # a contact body fitted to the skin covers the joints below it
        self.touch_body = self.touch & ~bare
        self.touch_tip[bare], self.touch_radius[bare] = 0.0, 0.0

    def flesh_at(self, joint: int, point: np.ndarray) -> float:
        """The depth of the flesh (metres) at ``point`` (the joint's frame), at the joint's vertex nearest it; ``inf``
        where no bone is under it or the joint has no vertices (see the module)."""
        skin = self.flesh_skin[joint]
        if not len(skin):
            return math.inf
        offset = skin - point
        return float(self.flesh_depth[joint][int(np.argmin(np.einsum("ij,ij->i", offset, offset)))])

    def _pair_contacts(self, table: JointTable, contacts, fit: float, positions: np.ndarray,
                       rotations: np.ndarray) -> None:
        """Fit the contact bodies of the joints ``contacts`` names and pair those that do not touch at rest."""
        def group(parts: tuple[str, ...]) -> list[int]:
            return sorted(joint for bone, joint in table.humanoid.items()
                          if any(part.rstrip("*") in bone for part in parts))

        covering = {joint for first, second in contacts for part in (*first, *second) if part.endswith("*")
                    for joint in group((part,))}
        pairs = {(min(a, b), max(a, b)) for first, second in contacts for a in group(first) for b in group(second)
                 if a != b and self.parents[a] != b and self.parents[b] != a}
        named = {joint for first, second in contacts for joint in group(first) + group(second)}
        movers = {joint for first, _ in contacts for joint in group(first)}
        for joint in movers:  # the joint and those above it in the first groups: an arm's hand, lower and upper arm
            chain, at = [joint], int(self.parents[joint])
            while at in movers:
                chain.append(at)
                at = int(self.parents[at])
            self.contact_chains[joint] = tuple(chain)
        self.held_bodies = {joint for joint, chain in self.contact_chains.items() if len(chain) > 1}
        for i in sorted({j for pair in pairs for j in pair}):
            skin = [table.skin[i]] if i < len(table.skin) else []
            if i in covering:
                for below in self._below(i, named):
                    if below < len(table.skin) and len(table.skin[below]):
                        at = positions[below] + quat_rotate(rotations[below], table.skin[below])
                        skin.append(quat_rotate(rotations[i] * CONJUGATE, at - positions[i]))
            points = np.concatenate(skin) if skin else np.zeros((0, 3))
            if len(points) < MIN_SKIN:
                continue
            size = float(np.linalg.norm(self.tip[i]))
            if i in covering and size > 1e-6:
                reach = float(np.quantile(points @ (self.tip[i] / size), REACH))
                self.contact_tip[i] = self.tip[i] / size * max(size, reach)
            self.contact_radius[i] = fitted_radius(points, self.contact_tip[i], fit)
            self.contact_fitted.add(i)
        ends = positions + quat_rotate(rotations, self.contact_tip)
        self.contact_pairs = tuple(
            (a, b) for a, b in sorted(pairs)
            if capsules_apart(positions[a], ends[a], positions[b], ends[b])
            > self.contact_radius[a] + self.contact_radius[b])

    def _below(self, joint: int, named: set[int]) -> list[int]:
        """The joints below ``joint`` reached through joints not in ``named``."""
        out, todo = [], [joint]
        while todo:
            for child in np.flatnonzero(self.parents == todo.pop()).tolist():
                if child not in named:
                    out.append(child)
                    todo.append(child)
        return out

    def limits_of(self, boxes: dict[str, Box]) -> JointLimits:
        """The limits of ``boxes`` (VRM 1.0 humanoid bone -> box) on the joints the solver turns (not a constrained
        one): what ``limits`` gives the solver, and what a bench measures a pose against."""
        eligible = self.jointed.copy()
        eligible[self.constrained] = False
        return JointLimits.of(self.humanoid, self.rest_world, boxes, eligible)

    def frames(self, pose: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Positions and rotations of the joints in the model's frame in ``pose`` (size × 4, relative to rest, as
        ``Solver.pose`` gives it; None: at rest)."""
        local = self.rest if pose is None else quat_mul(self.rest, pose)
        positions = np.zeros((self.size, 3))
        rotations = np.zeros((self.size, 4))
        for i in range(self.size):  # parents come first
            up = self.parents[i]
            if up < 0:
                positions[i], rotations[i] = self.offsets[i], local[i]
            else:
                positions[i] = positions[up] + quat_rotate(rotations[up], self.offsets[i])
                rotations[i] = quat_mul(rotations[up], local[i])
        return positions, rotations

    def deepest_contact(self, positions: np.ndarray, rotations: np.ndarray) -> tuple[float, tuple[int, int] | None]:
        """How deep (metres) the body of a pair of ``contact_pairs`` is in the other's the most, with the joints in
        ``positions`` and ``rotations`` (``frames``), and that pair (0 and None: all apart)."""
        ends = positions + quat_rotate(rotations, self.contact_tip)
        most, deepest = 0.0, None
        for a, b in self.contact_pairs:
            depth = float(self.contact_radius[a] + self.contact_radius[b]) \
                - capsules_apart(positions[a], ends[a], positions[b], ends[b])
            if depth > most:
                most, deepest = depth, (a, b)
        return most, deepest

    def mjcf(self, timestep: float) -> str:
        """The body as an MJCF document, the step ``timestep`` seconds."""
        def numbers(values) -> str:
            return " ".join(f"{float(v):.9g}" for v in np.ravel(values))

        lines: list[str] = []
        planting = len(self.ground) > 0
        # the welds' stiffness and damping written as they are (MuJoCo's negative solref), as of a time constant of one
        # step: MuJoCo takes at least two steps for a time constant it is given, and the feet slide in them
        stiffness, damping = 1.0 / (timestep * PLANT_DAMPING) ** 2, 2.0 / timestep
        paired = {j for pair in self.contact_pairs for j in pair}
        core = 1.0 if self.clearance is None else CONTACT_CORE  # held targets: push out only what goes deeper

        def write(i: int, indent: str) -> None:
            inertia = max(float(self.inertia[i]), 1e-9)
            mocap = ' mocap="true"' if self.parents[i] < 0 else ""  # a root: turned to its target (Solver.advance)
            lines.append(f'{indent}<body name="b{i}"{mocap} pos="{numbers(self.offsets[i])}" '
                         f'quat="{numbers(self.rest[i][XYZW_TO_WXYZ])}" gravcomp="{1.0 - float(self.gravity[i]):.9g}">')
            lines.append(f'{indent}  <inertial pos="{numbers(self.com[i])}" mass="{float(self.mass[i]):.9g}" '
                         f'diaginertia="{inertia:.9g} {inertia:.9g} {inertia:.9g}"/>')
            if self.jointed[i]:
                lines.append(f'{indent}  <joint name="j{i}" type="ball" stiffness="{float(self.kp[i]):.9g}" '
                             f'damping="{float(self.kd[i]):.9g}" armature="{float(self.armature[i]):.9g}"/>')
            if i in paired:  # a contact body: only its pairs below touch (contype and conaffinity 0)
                size = f"{float(self.contact_radius[i]) * core:.9g}"
                if float(np.linalg.norm(self.contact_tip[i])) < 1e-4:
                    lines.append(f'{indent}  <geom name="g{i}" type="sphere" size="{size}" contype="0" conaffinity="0"/>')
                else:
                    lines.append(f'{indent}  <geom name="g{i}" type="capsule" fromto="0 0 0 {numbers(self.contact_tip[i])}" '
                                 f'size="{size}" contype="0" conaffinity="0"/>')
            for child in np.flatnonzero(self.parents == i):
                write(int(child), indent + "  ")
            lines.append(f"{indent}</body>")

        for root in self.roots:
            write(int(root), "    ")
        contact = ["  <contact>", *(f'    <pair geom1="g{a}" geom2="g{b}" condim="1" solref="0.02 {CONTACT_DAMPING:.9g}"/>'
                                    for a, b in self.contact_pairs),
                   "  </contact>"] if self.contact_pairs else []
        plants = [f'    <weld name="plant{int(top)}" body1="world" body2="b{int(top)}" '
                  f'solref="{-stiffness:.9g} {-damping:.9g}" active="false"/>'
                  for top in self.ground_tops] if planting else []  # a foot held where it was set down (Ground)
        return "\n".join(['<mujoco model="articulation">', '  <compiler inertiafromgeom="false"/>',
                          f'  <option timestep="{timestep:.9g}" integrator="implicitfast" gravity="{numbers(GRAVITY)}">' + '</option>',
                          "  <worldbody>", *lines, "  </worldbody>", *contact,
                          *(["  <equality>", *plants, "  </equality>"] if plants else []), "</mujoco>"])


class Clearance:
    """A target pose's first groups' bodies turned out of the bodies they are paired with (see the module): the pose's
    frames from a copy of the body's model (its kinematics only, not stepped), the distances from points along each held
    body's line to the other body's line. Every tick, so in few numpy steps: the frames of only the bodies it reads, the
    lines turned once per body, the Jacobian of the turned joints for all of them at once."""

    def __init__(self, body: Body, hz: float, bodies: np.ndarray, qpos: np.ndarray):
        # the extra "physics" (see Solver)
        from mujoco import MjData, MjModel, mj_kinematics  # pyright: ignore[reportAttributeAccessIssue]

        self._kinematics = mj_kinematics
        self.body = body
        self.clearance = float(body.clearance or 0.0)
        self.model = MjModel.from_xml_string(body.mjcf(1.0 / hz))
        self.data = MjData(self.model)
        self.given = MjData(self.model)  # the frames of the targets as given (without the turns)
        held = body.held_bodies
        pairs = [(a, b) if a in held else (b, a) for a, b in body.contact_pairs if a in held or b in held]
        chains = {joint: body.contact_chains[joint] for joint in held}
        moved = sorted({a for a, _ in pairs})
        other = sorted({b for _, b in pairs})
        self.turned = np.array(sorted({j for chain in chains.values() for j in chain}), dtype=np.int64)
        # MuJoCo's bodies of the moved, other and turned joints, and where q's rows go in its qpos
        self._moved_at, self._other_at = bodies[moved], bodies[other]
        self._top_at = bodies[[chains[a][-1] for a in moved]]  # the top of each moved body's chain (its pivot)
        self._turned_at = bodies[self.turned]
        self._qpos = qpos.ravel()
        self._q = (np.asarray(body.moving, dtype=np.int64)[:, None] * 4 + XYZW_TO_WXYZ).ravel()
        self._moved_tip = body.contact_tip[moved][:, :, None]
        self._other_tip = body.contact_tip[other][:, :, None]
        # per point (CLEARANCE_POINTS along each pair's held body): its body, the body it is held from, how far along
        count = CLEARANCE_POINTS
        self._moved_of = np.repeat([moved.index(a) for a, _ in pairs], count).astype(np.int64)
        self._other_of = np.repeat([other.index(b) for _, b in pairs], count).astype(np.int64)
        self._along = np.tile(np.linspace(0.0, 1.0, count), len(pairs))[:, None]
        apart_of = [float(body.contact_radius[a] + body.contact_radius[b]) for a, b in pairs]
        self.apart = np.repeat(apart_of, count)  # lines this far apart touch
        tips = body.contact_tip[[b for _, b in pairs]]
        self._line_scale = np.repeat(1.0 / np.maximum(np.einsum("ni,ni->n", tips, tips), 1e-12), count)
        slot = {int(j): c for c, j in enumerate(self.turned)}
        self._turns = np.zeros((len(self._along), len(self.turned)))  # 1 where a turned joint moves a point
        for k, (a, _) in enumerate(pairs):
            self._turns[k * count:(k + 1) * count, [slot[j] for j in chains[a]]] = 1.0
        self._damping = CLEARANCE_DAMPING**2 * np.eye(3 * len(self.turned))
        self.offset = np.zeros((len(self.turned), 3))  # each turned joint's turn on top of its target (rotation vector)
        self.kept_for = np.zeros((len(self.turned), 1))  # seconds each turn has been kept (less the seconds since)
        self.rounds = 0  # the steps that found a point within the band (since made)
        self.h = 1.0 / hz  # the turns are stepped every h seconds of the world's time, however its ticks cut it
        self._since = 0.0  # seconds of the world's time since the last step
        self._last: np.ndarray | None = None  # the targets of the tick before

    def take(self, other: Clearance) -> None:
        """Go on from ``other``'s turns (a clearance of the same body): those it holds and the seconds each is kept."""
        self.offset[:] = other.offset
        self.kept_for[:] = other.kept_for
        self._since = other._since

    def hold(self, targets: np.ndarray, pose: np.ndarray, dt: float, max_steps: int) -> np.ndarray:
        """``targets`` (size × 4, unit) with the joints of the chains turned so their bodies are held out (a constrained
        joint is put where ``pose`` has it), the turns carried from the tick before over ``dt`` seconds: stepped at each
        ``h`` of the world's time the tick passes (at most ``max_steps``; the time before is dropped), toward the
        targets blended from the tick before's to these at that time. Stepped at each tick, by its time, the turns came
        out otherwise as a world's ticks were longer or shorter: a hand passing the hips into a motion behind the back
        went round them in one run and stayed on their side in another, at the same motion's time."""
        dt = max(float(dt), 0.0)
        last = targets if self._last is None else self._last
        self._last = targets.copy()
        begin = self._since
        self._since += dt
        steps = int(self._since / self.h + 1e-6)
        if not steps:
            out = targets.copy()
            out[self.turned] = turned_by(targets[self.turned], self.offset)
            return out
        self._since = max(self._since - steps * self.h, 0.0)
        out = targets
        for k in range(max(steps - max_steps, 0) + 1, steps + 1):
            share = (k * self.h - begin) / dt
            out = self._step(targets if share >= 1.0 - 1e-6 else blend_rotations(last, targets, share), pose)
        if self._since > 1e-6 * self.h:  # the tick ends after its last step: these targets, turned as the step left them
            out = targets.copy()
            out[self.turned] = turned_by(targets[self.turned], self.offset)
        return out

    def _step(self, targets: np.ndarray, pose: np.ndarray) -> np.ndarray:
        """``targets`` held out as ``hold`` has it, the turns stepped by ``h``."""
        dt = self.h
        back = min(dt / CLEARANCE_RELAX, 1.0)  # the share of a turn going back to 0
        arcs: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        rounding = np.zeros_like(self.kept_for)
        if self.offset.any():  # the turns may hold a point on the side of a body its own target is not on
            # decided where the turns carried hold the points, before any goes back: pushes found after a kept turn
            # went back would push the point out from where it no longer is
            _, _, away, distance, push = self._points(targets, pose)
            rows = np.flatnonzero((push > 0.0) & (distance > 1e-9))
            if len(rows):
                which, around, arc, share = self._around(targets, pose, rows, away[rows] / distance[rows, None],
                                                         distance[rows], dt)
                if len(which):
                    # going round, a chain's turns do not also go back (through the body): kept by the share moved
                    # round, for AROUND_KEEP seconds at most (where the pushes of the bodies about a point hold it
                    # against its way round, the turns would hold it there for good)
                    rounding = (self._turns[rows[which]] * share[:, None]).max(axis=0)[:, None]
                    arcs = rows[which], around, arc
        kept, self.kept_for = kept_while_round(rounding, self.kept_for, dt)
        self.offset *= 1.0 - back * (1.0 - kept)  # a turn no longer needed goes back to 0
        out, point, away, distance, push = self._points(targets, pose)
        rows = np.flatnonzero((push > 0.0) & (distance > 1e-9))
        if not len(rows) and arcs is None:
            return out
        if len(rows):
            self.rounds += 1
        direction = away[rows] / distance[rows, None]
        at, need, turns = point[rows], push[rows], self._turns[rows]
        if arcs is not None:
            moved, around, arc = arcs
            at, direction = np.concatenate([at, point[moved]]), np.concatenate([direction, around])
            need, turns = np.concatenate([need, arc]), np.concatenate([turns, self._turns[moved]])
        xpos, xmat = self.data.xpos, self.data.xmat
        # a ball joint turns about its body's axes e: the point moves (R e) × (p - x), along the direction by
        # e · Rᵀ((p - x) × d); as rows: ((p - x) @ [d]×) @ R
        lever = (at[:, None, :] - xpos[self._turned_at]) @ (direction[:, SKEW_PARTS] * SKEW_SIGNS)
        part = (lever[:, :, None, :] @ xmat[self._turned_at].reshape(-1, 3, 3))[:, :, 0, :]
        jac = (part * turns[:, :, None]).reshape(len(at), -1)
        # weighted least squares: a point's weight grows from 0 with its push, so a point coming into the band
        # does not hold the others where they are at once
        weighted = jac.T * (need / (need + CLEARANCE_WEIGHT))
        turn = np.linalg.solve(weighted @ jac + self._damping, weighted @ need).reshape(-1, 3)
        size = np.sqrt(np.einsum("ni,ni->n", turn, turn))
        most = CLEARANCE_SPEED * dt  # radians a joint's turn may change in this tick
        turn *= np.minimum(most / np.maximum(size, 1e-12), 1.0)[:, None]
        self.offset += turn
        out[self.turned] = turned_by(out[self.turned], turn)
        return out

    def _points(self, targets: np.ndarray, pose: np.ndarray) -> tuple[np.ndarray, ...]:
        """``targets`` with the chains turned by the turns now (``offset``; a constrained joint where ``pose`` has it
        for the frames), and of each held point there: its place, its way out from the other body's line, its distance
        from that line and the push it needs (``data`` left with those frames)."""
        out = targets.copy()
        out[self.turned] = turned_by(targets[self.turned], self.offset)
        q = out.copy()
        q[self.body.constrained] = pose[self.body.constrained]
        data = self.data
        data.qpos[self._qpos] = q.ravel()[self._q]
        self._kinematics(self.model, data)
        xpos, xmat = data.xpos, data.xmat
        moved_tip = (xmat[self._moved_at].reshape(-1, 3, 3) @ self._moved_tip)[:, :, 0]
        other_tip = (xmat[self._other_at].reshape(-1, 3, 3) @ self._other_tip)[:, :, 0]
        point = xpos[self._moved_at][self._moved_of] + self._along * moved_tip[self._moved_of]
        from_start = point - xpos[self._other_at][self._other_of]
        line = other_tip[self._other_of]
        t = np.minimum(np.maximum(np.einsum("ni,ni->n", from_start, line) * self._line_scale, 0.0), 1.0)
        away = from_start - t[:, None] * line
        distance = np.sqrt(np.einsum("ni,ni->n", away, away))
        return out, point, away, distance, clearance_push(distance - self.apart, self.clearance, CLEARANCE_BAND)

    def _around(self, targets: np.ndarray, pose: np.ndarray, rows: np.ndarray, direction: np.ndarray,
                distance: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Of the held points ``rows`` (``direction``: away from the body they are held from, ``distance`` from its
        line), those whose place in ``targets`` as given lies clear of that body on another side (``AROUND_FROM``): their
        indices in ``rows``, the directions about the body toward that side, how far to move them this tick, and how
        much each is moved round (0..1: from the side ``AROUND_FROM`` begins and the clear of its place)."""
        q = targets.copy()
        q[self.body.constrained] = pose[self.body.constrained]
        given = self.given
        given.qpos[self._qpos] = q.ravel()[self._q]
        self._kinematics(self.model, given)
        xpos, xmat = given.xpos, given.xmat
        moved, other = self._moved_of[rows], self._other_of[rows]
        moved_tip = (xmat[self._moved_at].reshape(-1, 3, 3) @ self._moved_tip)[:, :, 0]
        other_tip = (xmat[self._other_at].reshape(-1, 3, 3) @ self._other_tip)[:, :, 0]
        from_start = xpos[self._moved_at][moved] + self._along[rows] * moved_tip[moved] - xpos[self._other_at][other]
        line = other_tip[other]
        t = np.minimum(np.maximum(np.einsum("ni,ni->n", from_start, line) * self._line_scale[rows], 0.0), 1.0)
        away = from_start - t[:, None] * line
        far = np.maximum(np.sqrt(np.einsum("ni,ni->n", away, away)), 1e-12)
        # clear of the band: 1; at the clearance or nearer: 0 (a target in the body is held where it is)
        clear = 1.0 - np.minimum(clearance_push(far - self.apart[rows], self.clearance, CLEARANCE_BAND)
                                 / CLEARANCE_BAND, 1.0)
        side = away / far[:, None]
        cos = np.einsum("ni,ni->n", side, direction)
        near, opposite = np.cos(np.radians(AROUND_FROM))
        share = np.minimum(np.maximum((near - cos) / (near - opposite), 0.0), 1.0)
        share = share * share * (3.0 - 2.0 * share) * clear
        around = side - cos[:, None] * direction  # its part across the held point's direction: about the body
        size = np.sqrt(np.einsum("ni,ni->n", around, around))
        angle = np.arccos(np.minimum(np.maximum(cos, -1.0), 1.0))
        # a limb hangs from the top of its chain: the shorter way round that passes the body's side away from that top
        # would wrap the limb round the body; it goes the other way, past the top's side
        top = xpos[self._top_at][moved] - xpos[self._other_at][other]
        t = np.minimum(np.maximum(np.einsum("ni,ni->n", top, line) * self._line_scale[rows], 0.0), 1.0)
        top -= t[:, None] * line
        top /= np.maximum(np.sqrt(np.einsum("ni,ni->n", top, top)), 1e-12)[:, None]
        wraps = (np.einsum("ni,ni->n", around, top) < 0.0) & (cos < -np.einsum("ni,ni->n", direction, top))
        around[wraps] *= -1.0
        angle[wraps] = 2.0 * np.pi - angle[wraps]
        which = np.flatnonzero((share > 0.0) & (size > 1e-6))
        step = min(dt / CLEARANCE_RELAX, 1.0)
        return which, around[which] / size[which, None], share[which] * distance[which] * angle[which] * step, \
            share[which]


Quat = tuple[float, float, float, float]
Vec = tuple[float, float, float]


def _turned(q: Quat, v: Vec) -> Vec:
    """``v`` turned by the unit rotation ``q`` (x, y, z, w), in floats: a few points a tick cost less than in numpy."""
    qx, qy, qz, qw = q
    x, y, z = v
    tx, ty, tz = 2.0 * (qy * z - qz * y), 2.0 * (qz * x - qx * z), 2.0 * (qx * y - qy * x)
    return x + qw * tx + qy * tz - qz * ty, y + qw * ty + qz * tx - qx * tz, z + qw * tz + qx * ty - qy * tx


def _times(a: Quat, b: Quat) -> Quat:
    """The rotation ``a`` × ``b`` (x, y, z, w), in floats (``quat_mul`` of one row)."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz)


def _inverse(q: Quat) -> Quat:
    return -q[0], -q[1], -q[2], q[3]


def _quat(row: np.ndarray) -> Quat:
    x, y, z, w = row.tolist()
    return x, y, z, w


def _heading_turn(turn: Quat, heading: Quat, weight: float) -> tuple[float, float]:
    """The turn about the vertical (the model's Y) from ``turn``'s heading toward ``heading``'s, ``weight`` (0..1) of
    the way, as the Y and W of its quaternion: turned by it, ``turn`` keeps its tilt (its turn about the horizontal
    axes) and has ``heading``'s heading at 1."""
    _, y, _, w = _times(heading, _inverse(turn))  # from turn to heading; its part about Y is the change of heading
    y, w = (y, w) if w >= 0.0 else (-y, -w)
    y, w = weight * y, 1.0 - weight + weight * w
    size = math.hypot(y, w)
    return (0.0, 1.0) if size < 1e-12 else (y / size, w / size)


def _wxyz(row: Sequence[float]) -> Quat:
    """A rotation as MuJoCo keeps it (w x y z), as x y z w."""
    w, x, y, z = row
    return x, y, z, w


def _vec(row: Sequence[float]) -> Vec:
    x, y, z = row
    return x, y, z


def _plus(a: Vec, b: Vec) -> Vec:
    return a[0] + b[0], a[1] + b[1], a[2] + b[2]


def _minus(a: Vec, b: Vec) -> Vec:
    return a[0] - b[0], a[1] - b[1], a[2] - b[2]


def _dot(a: Vec, b: Vec) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a: Vec, b: Vec) -> Vec:
    return a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]


def _about(axis: Vec, angle: float) -> Quat:
    """The rotation by ``angle`` radians about the unit ``axis``."""
    s = math.sin(0.5 * angle)
    return axis[0] * s, axis[1] * s, axis[2] * s, math.cos(0.5 * angle)


def _arc(a: Vec, b: Vec) -> Quat:
    """The shortest rotation that turns the direction of ``a`` to that of ``b`` (neither 0 nor opposite)."""
    x, y, z = _cross(a, b)
    w = float(np.sqrt(_dot(a, a) * _dot(b, b))) + _dot(a, b)
    n = float(np.sqrt(x * x + y * y + z * z + w * w))
    return x / n, y / n, z / n, w / n


def _times_scalar(v: Vec, s: float) -> Vec:
    return v[0] * s, v[1] * s, v[2] * s


def _rotation(v: Vec) -> Quat:
    """The unit rotation of the rotation vector ``v`` (radians about its direction): ``rotation_of`` of one row."""
    angle = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    scale = math.sin(0.5 * angle) / angle if angle > 1e-12 else 0.5
    return v[0] * scale, v[1] * scale, v[2] * scale, math.cos(0.5 * angle)


def _solve_symmetric(xx: float, yy: float, zz: float, xy: float, xz: float, yz: float, b: Vec) -> Vec:
    """x with A x = ``b`` for the symmetric, positive definite A of the parts given (by its cofactors)."""
    cx, cy, cz = yy * zz - yz * yz, xz * yz - xy * zz, xy * yz - xz * yy
    det = xx * cx + xy * cy + xz * cz
    vx = cx * b[0] + cy * b[1] + cz * b[2]
    vy = cy * b[0] + (xx * zz - xz * xz) * b[1] + (xy * xz - xx * yz) * b[2]
    vz = cz * b[0] + (xy * xz - xx * yz) * b[1] + (xx * yy - xy * xy) * b[2]
    return vx / det, vy / det, vz / det


def _reach(h: Vec, k: Vec, f: Vec, bend: Vec, goal: Vec) -> tuple[Quat, Quat] | None:
    """The turns (the model's frame) that put a two-bone limb's end ``f`` on ``goal``, the limb's top at ``h`` and its
    middle at ``k``: the middle's about ``bend`` (its hinge) to the top's distance from ``goal``, then the top's toward
    it. None when the limb lies along the hinge."""
    thigh, shin = _minus(k, h), _minus(f, k)
    along = _dot(shin, bend)
    shin_across = _minus(shin, (bend[0] * along, bend[1] * along, bend[2] * along))
    across = _dot(thigh, bend)
    thigh_across = _minus(thigh, (bend[0] * across, bend[1] * across, bend[2] * across))
    radius = math.sqrt(_dot(thigh_across, thigh_across) * _dot(shin_across, shin_across))
    if radius < 1e-9:
        return None
    to_goal = _minus(goal, h)
    # |thigh + shin turned by θ|² = |goal − top|²: the turn's part across the hinge
    wanted = 0.5 * (_dot(to_goal, to_goal) - _dot(thigh, thigh) - _dot(shin, shin)) - across * along
    angle = math.atan2(_dot(_cross(thigh_across, shin_across), bend), _dot(thigh_across, shin_across))
    theta = math.acos(min(max(wanted / radius, -1.0), 1.0)) - angle  # bent the middle's way
    middle_turn = _about(bend, theta)
    reached = _plus(k, _turned(middle_turn, shin))
    return _arc(_minus(reached, h), to_goal), middle_turn


class Ground:
    """Where the root joints stand and how far they are tilted, from the ground joints that bear, and the legs turned so
    a foot that bears stays where it was set down (see the module). A tick handles a few joints, the roots and the
    legs, so it works in floats."""

    def __init__(self, body: Body):
        self.body = body
        self._joints = body.ground.tolist()
        self._tips: list[Vec] = [(x, y, z) for x, y, z in body.contact_tip[body.ground].tolist()]
        self._radii: list[float] = body.contact_radius[body.ground].tolist()
        self._roots = body.roots.tolist()
        self._root_rest = [_quat(q) for q in body.rest[body.roots]]
        self._tops = body.ground_tops.tolist()
        self._top_rest = [_quat(q) for q in body.rest[body.ground_tops]]
        self._top_parents = body.parents[body.ground_tops].tolist()
        parents = body.parents.tolist()
        chain: set[int] = set()  # the ground joints and the joints above them, to place from the targets
        for joint in self._joints:
            while joint >= 0 and joint not in chain:
                chain.add(joint)
                joint = parents[joint]
        self._chain = [(j, parents[j], tuple(body.offsets[j].tolist()), _quat(body.rest[j])) for j in sorted(chain)]
        self._chain_rows = np.array(sorted(chain), dtype=np.int64)
        self.legs = self._legs(parents)
        # each leg's hip's parent (-1: none) and the inverses of the hip's, knee's and foot's rest rotations
        self._leg_rests = [(parents[hip], _inverse(_quat(body.rest[hip])), _inverse(_quat(body.rest[knee])),
                            _inverse(_quat(body.rest[foot]))) for foot, knee, hip, _, _ in self.legs]
        # each leg's length from the hip to the foot, straight, less PLANT_SLACK
        self._leg_reach = [float(np.linalg.norm(body.offsets[knee]) + np.linalg.norm(body.offsets[foot])) - PLANT_SLACK
                           for foot, knee, _, _, _ in self.legs]
        positions, rotations = body.frames()
        rest = self._ends(positions[self._joints].tolist(), rotations[self._joints].tolist())
        self.rest = np.array(rest)  # the points at rest
        self._rest_heights = [p[1] for p in rest]
        self.lean = self._lean(positions) if body.balance >= 0 else 0.0  # the balanced joint's lean at rest
        self.offset = np.zeros(3)  # metres the roots stand off their rest places
        self.drop = 0.0  # metres the roots stand below the height the solved feet give, so the held legs reach (offset)
        self.tilt = 0.0  # radians about the model's X the roots are tilted (balance)
        self._placed: list[Vec] | None = None  # the targets' points after the last tick (with the offset)
        self._planted: list[tuple[float, float] | None] = [None] * len(self.legs)  # where each foot was set (X, Z)
        self._headings: list[Quat] = [(0.0, 0.0, 0.0, 1.0)] * len(self.legs)  # each foot's turn as it was set down
        self._reaches: list[list[tuple[float, float]] | None] = [None] * len(self.legs)  # each held foot's points
        # across the floor from its joint (X, Z), at the turn it is held at, in the tick before
        self.hold = [0.0] * len(self.legs)  # how far each foot is held where it was set (0..1)
        self.goals: list[Vec | None] = [None] * len(self.legs)  # where each foot is held (the model's frame); None: free
        self._yaw_ranges = self._ankle_yaw_ranges()
        self.turns: list[Quat] = [(0.0, 0.0, 0.0, 1.0)] * len(self.legs)  # the turn each held foot is held at
        self._dt = 0.0

    def _legs(self, parents: list[int]) -> list[tuple[int, int, int, Vec, list[int]]]:
        """Each top ground joint (foot) whose parent (knee) and its parent (hip) are driven joints: the foot, knee and
        hip, the axis the knee bends about in the hip's frame at rest (the model's X), and the foot's points."""
        top_of = {}
        for i, joint in enumerate(self._joints):
            at = joint
            while at not in self._tops:
                at = parents[at]
            top_of[i] = at
        body, count = self.body, len(self._joints)
        driven = body.jointed.copy()
        driven[body.constrained] = False
        legs = []
        for foot in self._tops:
            knee = parents[foot]
            hip = parents[knee] if knee >= 0 else -1
            if hip < 0 or not (driven[knee] and driven[hip]):
                continue
            axis = _turned(_inverse(_quat(body.rest_world[hip])), (1.0, 0.0, 0.0))
            points = [i for i in range(count) if top_of[i] == foot] + [count + i for i in range(count) if top_of[i] == foot]
            legs.append((foot, knee, hip, axis, points))
        return legs

    def _ankle_yaw_ranges(self) -> list[tuple[Vec, float, float, float, float] | None]:
        """Each leg's foot joint's range about the model's Y (``Body.limits``), as the row of its rest frame that turns a
        turn's vector part to the model's Y, the tangents of the half angles of the range's ends, and the ends
        (radians); None: the foot joint has no limits."""
        limits = self.body.limits
        rows = {} if limits is None else {int(j): k for k, j in enumerate(limits.joints.tolist())}
        out: list[tuple[Vec, float, float, float, float] | None] = []
        for foot, *_ in self.legs:
            k = rows.get(foot)
            if k is None or limits is None:
                out.append(None)
                continue
            fx, fy, fz = limits.frame[k][1].tolist()
            low, high = float(limits.low[k][1]), float(limits.high[k][1])
            room = min(ANKLE_YAW_ROOM, 0.5 * (high - low))
            low, high = low + room, high - room
            out.append(((fx, fy, fz), math.tan(0.5 * low), math.tan(0.5 * high), low, high))
        return out

    def _beyond_yaw(self, n: int, local: Quat) -> float:
        """Radians the foot of leg ``n`` turned by ``local`` (relative to rest) is beyond its range about the model's Y
        (positive beyond the high end, negative below the low end, 0 inside or with no limits)."""
        yaw_range = self._yaw_ranges[n]
        if yaw_range is None:
            return 0.0
        (fx, fy, fz), low_tan, high_tan, low, high = yaw_range
        x, y, z, w = local
        y = fx * x + fy * y + fz * z
        if w < 0.0:
            y, w = -y, -w
        if low_tan * w <= y <= high_tan * w:
            return 0.0
        angle = 2.0 * math.atan2(y, w)
        return angle - high if angle > high else angle - low

    def _ends(self, at: Sequence[Sequence[float]], turn: Sequence[Sequence[float]]) -> list[Vec]:
        """The joint's end and the capsule's end of each ground joint (``at`` and ``turn`` of each), lowered by its
        radius: the joints' ends first."""
        joints: list[Vec] = []
        ends: list[Vec] = []
        for (x, y, z), (qx, qy, qz, qw), tip, r in zip(at, turn, self._tips, self._radii):
            ex, ey, ez = _turned((qx, qy, qz, qw), tip)
            joints.append((x, y - r, z))
            ends.append((x + ex, y + ey - r, z + ez))
        return joints + ends

    def _lean(self, positions: np.ndarray) -> float:
        """Radians the balanced joint leans forward (+Z) over the middle of the feet."""
        middle = positions[self._tops].mean(axis=0) if self._tops else positions[self._joints].mean(axis=0)
        top = positions[self.body.balance]
        return float(np.arctan2(top[2] - middle[2], max(float(top[1] - middle[1]), 0.1)))

    def points(self, positions: np.ndarray, rotations: np.ndarray) -> np.ndarray:
        """The ends of each ground joint's contact capsule lowered by its radius (2 × ground joints, × 3)."""
        return np.array(self._ends(positions[self._joints].tolist(), rotations[self._joints].tolist()))

    def _frames(self, targets: np.ndarray) -> tuple[dict[int, Vec], dict[int, Quat]]:
        """The positions and rotations of the ground joints and the joints above them in ``targets``, the roots at
        their rest places."""
        at: dict[int, Vec] = {}
        turn: dict[int, Quat] = {}
        for (joint, parent, offset, rest), (x, y, z, w) in zip(self._chain, targets[self._chain_rows].tolist()):
            local = _times(rest, (x, y, z, w))
            if parent < 0:
                at[joint], turn[joint] = offset, local
            else:
                at[joint] = _plus(at[parent], _turned(turn[parent], offset))
                turn[joint] = _times(turn[parent], local)
        return at, turn

    def place(self, targets: np.ndarray, positions: np.ndarray, rotations: np.ndarray, root: np.ndarray,
              dt: float) -> np.ndarray:
        """``targets`` (size × 4) tilted (``balance``) and with the legs turned so the feet that bear stay where they
        were set down, and the roots' place for the next steps (``offset``); ``positions`` and ``rotations``: the
        frames after the last steps, the roots ``root`` metres off their rest places. The height is the solved feet's,
        so a sole is on the floor as it is drawn; which points bear, and the place across the floor, are the targets',
        so a foot the motion lifts is let go and the roots are not pulled after a foot held back."""
        ry = float(root[1]) + self.drop  # the roots' height the solved feet gave in the tick before
        solved = self._ends(positions[self._joints].tolist(), rotations[self._joints].tolist())
        low = min(p[1] - ry - r for p, r in zip(solved, self._rest_heights))
        dt = max(float(dt), 0.0)
        if self.body.balance >= 0:
            lean = self._lean(positions) - self.lean
            self.tilt = min(max(self.tilt - min(dt / BALANCE_SETTLE, 1.0) * lean, -MAX_BALANCE), MAX_BALANCE)
        targets = self.tilted(targets, rotations)
        at, turn = self._frames(targets)
        here = self._ends([at[j] for j in self._joints], [turn[j] for j in self._joints])  # with the roots at rest
        lifts = [h[1] - r for h, r in zip(here, self._rest_heights)]
        tlow = min(lifts)
        bear = [max(0.0, 1.0 - (lift - tlow) / GROUND_BAND) ** 2 for lift in lifts]
        total = sum(bear)  # 1 or more: the lowest point bears wholly
        settle = float(np.exp(-dt / GROUND_SETTLE))
        ox, oz = self.offset[0], self.offset[2]
        if self._placed is not None:  # the bearing points stay where they were
            ox = sum(w * (p[0] - h[0]) for w, p, h in zip(bear, self._placed, here)) / total
            oz = sum(w * (p[2] - h[2]) for w, p, h in zip(bear, self._placed, here)) / total
        ox, oz = ox * settle, oz * settle
        self._placed = [(x + ox, y, z + oz) for x, y, z in here]
        self.offset = np.array((ox, -low, oz))
        self._dt = dt
        return self._plant(targets, at, turn, here, bear, settle, positions, rotations)

    def _plant(self, targets: np.ndarray, at: dict[int, Vec], turn: dict[int, Quat], here: list[Vec],
               bear: list[float], settle: float, positions: np.ndarray, rotations: np.ndarray) -> np.ndarray:
        """``targets`` with each leg whose foot bears turned so the foot (its joint) is where it was set down, as far as
        the foot bears: the knee about its hinge to the hip's distance from there, then the hip toward it, the foot
        at the heading it was set down at (``turns``), its tilt the targets'. As the targets tilt the foot, where it is
        held moves so its points that bear (``here``, ``bear``) stay where they were: it rolls about them, not about
        its joint. Where it was set down goes toward where the targets put it in ``GROUND_SETTLE`` seconds
        (``settle``), as the roots' offset does. The roots come down (``drop``) so far that each held leg reaches its
        foot (``_short``)."""
        out = targets
        ox, oy, oz = self.offset.tolist()
        # each held leg: its number, its goal (the roots at rest) and its heading's turn about Y (its y and w)
        held: list[tuple[int, Vec, float, float]] = []
        drop = 0.0
        for n, (foot, knee, hip, axis, points) in enumerate(self.legs):
            weight = max(bear[i] for i in points)
            free = at[foot]
            fx, fz = free[0] + ox, free[2] + oz
            planted, hold = self._planted[n], self.hold[n]
            if weight >= PLANT_ON:
                if planted is None:  # set down where it is drawn, so the weld holding it there does not pull it
                    planted = (float(positions[foot, 0]), float(positions[foot, 2]))
                    self._headings[n], self._reaches[n] = _quat(rotations[foot]), None
                hold = 1.0
            elif weight <= 0.0 and planted is not None:
                hold = max(hold - self._dt / PLANT_RELEASE, 0.0)
            if planted is None or hold <= 0.0:
                self._planted[n], self.hold[n], self.goals[n], self._reaches[n] = None, 0.0, None, None
                continue
            hy, hw = _heading_turn(turn[foot], self._headings[n], hold)
            cos, sin = hw * hw - hy * hy, 2.0 * hy * hw  # the turn about Y: X' = X cos + Z sin, Z' = Z cos - X sin
            reaches = [((h[0] - free[0]) * cos + (h[2] - free[2]) * sin, (h[2] - free[2]) * cos - (h[0] - free[0]) * sin)
                       for h in (here[i] for i in points)]
            was = self._reaches[n]
            self._reaches[n] = reaches
            weights = sum(bear[i] for i in points)
            if was is not None and weights > 0.0:  # the bearing points where they were: the joint moves against them
                planted = (planted[0] - sum(bear[i] * (r[0] - w[0]) for i, r, w in zip(points, reaches, was)) / weights,
                           planted[1] - sum(bear[i] * (r[1] - w[1]) for i, r, w in zip(points, reaches, was)) / weights)
            px, pz = fx + (planted[0] - fx) * settle, fz + (planted[1] - fz) * settle
            apart = float(np.hypot(px - fx, pz - fz))
            if apart > PLANT_REACH:
                px, pz = fx + (px - fx) * PLANT_REACH / apart, fz + (pz - fz) * PLANT_REACH / apart
            self._planted[n], self.hold[n] = (px, pz), hold
            goal = (free[0] + hold * (px - fx), free[1], free[2] + hold * (pz - fz))
            held.append((n, goal, hy, hw))
            drop = max(drop, hold * self._short(n, at[hip], free, goal))
        self.drop = drop
        if drop > 0.0:
            self.offset[1] = oy - drop
        for n, goal, hy, hw in held:
            foot, knee, hip, axis, _ = self.legs[n]
            free = at[foot]
            self.goals[n] = (goal[0] + ox, goal[1] + oy, goal[2] + oz)  # on the floor: the height without the drop
            goal = (goal[0], goal[1] + drop, goal[2])  # from the roots come down
            foot_turn = self.turns[n] = _times((0.0, hy, 0.0, hw), turn[foot])
            reach = None if abs(goal[0] - free[0]) + abs(goal[1] - free[1]) + abs(goal[2] - free[2]) < 1e-6 else \
                _reach(at[hip], at[knee], free, _turned(turn[hip], axis), goal)
            if out is targets:
                out = targets.copy()
            up_joint, hip_rest, knee_rest, foot_rest = self._leg_rests[n]
            hip_world, knee_world = turn[hip], turn[knee]
            if reach is not None:
                hip_turn, knee_turn = reach
                hip_world = _times(hip_turn, turn[hip])
                knee_world = _times(hip_turn, _times(knee_turn, turn[knee]))
                out[knee] = _times(knee_rest, _times(_inverse(hip_world), knee_world))
            local = _times(foot_rest, _times(_inverse(knee_world), foot_turn))
            beyond = self._beyond_yaw(n, local)
            if beyond != 0.0:  # the ankle cannot turn the foot to the heading it is held at: the leg twists about the
                # line from the hip to the foot by what is beyond (the foot stays where it is), as a person's hip turns
                line = _minus(at[hip], goal)
                size = math.sqrt(_dot(line, line))
                if size > 1e-9:
                    twist = _about((line[0] / size, line[1] / size, line[2] / size), beyond)
                    hip_world, knee_world = _times(twist, hip_world), _times(twist, knee_world)
                    local = _times(foot_rest, _times(_inverse(knee_world), foot_turn))
            if reach is not None or beyond != 0.0:
                up = turn[up_joint] if up_joint >= 0 else (0.0, 0.0, 0.0, 1.0)
                out[hip] = _times(hip_rest, _times(_inverse(up), hip_world))
            out[foot] = local
        return out

    def _short(self, n: int, hip: Vec, free: Vec, goal: Vec) -> float:
        """Metres the roots come down for leg ``n``, its hip at ``hip`` and its foot at ``free`` in the targets, to
        reach ``goal`` (all with the roots at rest) stretched no more than the targets stretch it or ``PLANT_SLACK``
        short of straight, whichever is straighter: 0 where it reaches."""
        dx, dy, dz = hip[0] - goal[0], hip[1] - goal[1], hip[2] - goal[2]
        fx, fy, fz = hip[0] - free[0], hip[1] - free[1], hip[2] - free[2]
        most = max(self._leg_reach[n] * self._leg_reach[n], fx * fx + fy * fy + fz * fz)
        across = dx * dx + dz * dz
        if across + dy * dy <= most:
            return 0.0
        return max(dy - math.sqrt(most - across), 0.0) if across < most else max(dy, 0.0)

    def tilted(self, targets: np.ndarray, rotations: np.ndarray) -> np.ndarray:
        """``targets`` (size × 4) with the roots tilted by ``tilt`` about the model's X and the top ground joints turned
        back by it in their parents' frames (``rotations``: the frames after the last steps, the tilt in them)."""
        if self.tilt == 0.0:
            return targets
        out = targets.copy()
        half = 0.5 * self.tilt
        tilt: Quat = (float(np.sin(half)), 0.0, 0.0, float(np.cos(half)))
        for joint, rest in zip(self._roots, self._root_rest):
            out[joint] = _times(_inverse(rest), _times(tilt, _times(rest, _quat(targets[joint]))))
        back = _inverse(tilt)
        for joint, rest, parent in zip(self._tops, self._top_rest, self._top_parents):
            up = _quat(rotations[parent])
            turn = _times(_inverse(up), _times(back, up))
            out[joint] = _times(_inverse(rest), _times(turn, _times(rest, _quat(targets[joint]))))
        return out


class GrabChain(NamedTuple):
    """The joints a grab of one joint reads and turns (``GrabReach``)."""
    path: list[int]  # from a root down to the grabbed joint
    turners: list[int]  # the places in ``path`` of the joints the grab turns, deepest first
    branches: list[tuple[int, int]]  # (a place in ``path`` above the grabbed joint whose rotation the turns change, a
    # humanoid joint hung on it off the path): the branches kept as the targets written turn them in the model's frame


class GrabReach:
    """Turns the targets of the joints above a grabbed joint so the point held reaches toward the finger: a pass is a
    damped least squares step weighted by the inertia each joint carries (``Body.carried``), so a light part (a hand,
    a forearm) turns before a heavy one (the chest) and a point near a joint moves the body above it rather than swing
    the limb about it; the limited joints are put into their boxes after each pass. The
    joints' springs drive the body to those targets with its weight, in the same steps as the rest: a grab is a part of
    the targets, not a pull on the body (a pull, MuJoCo's connect, against the limits made the body unstable).
    The turns are kept from tick to tick on top of the targets written (a motion plays on under the grab), so a few
    passes a tick reach the finger over the ticks. A humanoid limb hung on a turned joint off the grab's way (the other
    arm, the neck on a chest the grab leans) keeps the turn in the model's frame the targets written give it, against
    the joint it hangs on as solved: it hangs as it did, not swung with the chest the grab and the body's weight lean;
    what a hung joint's limits stop of that turn (a collarbone's narrow box) the joints hung on it take.
    A grab of a finger turns what a grab of its hand turns (``GRAB_LIGHT``): a finger's joints, too light to move what
    is above them, keep their targets (turned, they only jerked into their limits) and the hand's other fingers go
    with it. In floats: a few joints a tick cost less than in numpy."""

    def __init__(self, body: Body, limits: JointLimits | None):
        self.body = body
        self.limits = limits
        self._rows = {} if limits is None else {j: r for r, j in enumerate(limits.joints.tolist())}
        self._constrained = set(body.constrained.tolist())
        self._turned = set(body.moving.tolist()) - self._constrained
        self._rest = [_quat(row) for row in body.rest]
        self._offsets = [_vec(row) for row in body.offsets.tolist()]
        self._weights = np.maximum(body.carried, 1e-6).tolist()
        self._light = GRAB_LIGHT * float(body.carried.max())  # what the root carries: the whole body
        self._chains: dict[int, GrabChain] = {}
        self._below: dict[int, list[int]] = {}  # joint -> the humanoid joints turned hung on it (``_hung_on``)
        self._turns: dict[tuple[int, int], list[Quat]] = {}  # (slot, joint) -> its turners' turns on the written targets

    def _chain(self, joint: int) -> GrabChain:
        """The joints a grab of ``joint`` reads and turns."""
        if joint not in self._chains:
            body = self.body
            path = [joint]
            while body.parents[path[-1]] >= 0:
                path.append(int(body.parents[path[-1]]))
            path.reverse()
            turners = [n for n in range(len(path) - 1, 0, -1) if path[n] in self._turned
                       and not (self._weights[path[n]] < self._light and path[n] in self._rows)][:GRAB_TURNERS]
            on_path = set(path)
            top = min(turners) if turners else len(path)
            low = max(turners) if turners else len(path)  # what hangs on the deepest joint turned (a hand's other
            # fingers by the one grabbed) goes with it
            branches = [(n, c) for n in range(top, low)
                        for c in np.flatnonzero(body.parents == path[n]).tolist()
                        if c not in on_path and c in self._turned and body.kind[c] == KINDS.index("humanoid")]
            self._chains[joint] = GrabChain(path, turners, branches)
        return self._chains[joint]

    def _frames(self, path: list[int], local: list[Quat], root_at: Vec) -> tuple[list[Vec], list[Quat]]:
        """The positions and rotations of the joints of ``path`` with the targets ``local`` (one per joint of
        ``path``), the root ``root_at`` off its rest place."""
        rest, offsets = self._rest, self._offsets
        at: list[Vec] = []
        turn: list[Quat] = []
        for n, j in enumerate(path):
            here = _times(rest[j], local[n])
            if n == 0:
                at.append(_plus(offsets[j], root_at))
                turn.append(here)
            else:
                at.append(_plus(at[n - 1], _turned(turn[n - 1], offsets[j])))
                turn.append(_times(turn[n - 1], here))
        return at, turn

    def aim(self, targets: np.ndarray, pose: np.ndarray, root_at: np.ndarray,
            grabs: list[tuple[int, int, np.ndarray, np.ndarray]]) -> np.ndarray:
        """``targets`` (size × 4) with the joints above each grab (its slot, its joint, the point in the joint's frame,
        the finger in the model's frame) turned to bring the point toward the finger; ``pose``: the joints as solved
        (the constrained joints' are taken). A grab not given has let go: its turns are dropped."""
        out = targets.copy()
        constrained = self.body.constrained
        out[constrained] = pose[constrained]
        root = _vec(root_at.tolist())
        written = {j: _quat(out[j]) for _, joint, _, _ in grabs for j in self._chain(joint).path}
        local = dict(written)  # the targets of the joints on the grabs' paths, turned
        kept: dict[tuple[int, int], list[Quat]] = {}
        weights, rows_of, limits = self._weights, self._rows, self.limits
        for slot, joint, point, finger in grabs:
            path, turners, _ = self._chain(joint)
            turned = [path[n] for n in turners]
            if not turned:  # a root grabbed: nothing above it turns
                continue
            start = {j: local[j] for j in turned}  # with the turns of the grabs before this one (a shared chest)
            before = self._turns.get((slot, joint))
            if before is not None:
                for j, b in zip(turned, before):
                    local[j] = _times(b, local[j])
            limited = [(j, rows_of[j]) for j in turned if j in rows_of]
            held, goal = _vec(point.tolist()), _vec(finger.tolist())
            shares = [1.0 / weights[j] for j in turned]
            for _ in range(GRAB_PASSES):
                at, turn = self._frames(path, [local[j] for j in path], root)
                p = _plus(at[-1], _turned(turn[-1], held))
                arms = [_minus(p, at[n]) for n in turners]  # the point from each joint turned
                # the point moves by ω × arm for a turn ω (the model's frame) of a joint: J = -[arm]×,
                # J W⁻¹ Jᵀ = Σ (|arm|² I - arm armᵀ) / w
                xx = yy = zz = xy = xz = yz = 0.0
                for (ax, ay, az), share in zip(arms, shares):
                    xx += share * (ay * ay + az * az)
                    yy += share * (ax * ax + az * az)
                    zz += share * (ax * ax + ay * ay)
                    xy -= share * ax * ay
                    xz -= share * ax * az
                    yz -= share * ay * az
                even = GRAB_EVEN * (xx + yy + zz) / 3.0
                pull = _solve_symmetric(xx + even, yy + even, zz + even, xy, xz, yz,
                                        _times_scalar(_minus(goal, p), GRAB_GIVE))
                for n, j, arm, share in zip(turners, turned, arms, shares):
                    w = _times_scalar(_cross(arm, pull), share)  # Jᵀ W⁻¹: the joint's turn, the model's frame
                    local[j] = _times(local[j], _rotation(_turned(_inverse(turn[n]), w)))  # in its own frame, after
                if limits is not None:
                    for j, row in limited:
                        local[j] = limits.clamp_turn(local[j], row)
            kept[(slot, joint)] = [_times(local[j], _inverse(start[j])) for j in turned]
        self._turns = kept
        for j, q in local.items():
            out[j] = q
        hung = set(local)  # a limb hung on two grabs' paths (two fingers, both hands on one chest) is kept once
        for _, joint, _, _ in grabs:
            path, _, branches = self._chain(joint)
            todo = [(n, c) for n, c in branches if c not in hung]
            if not todo:
                continue
            _, was = self._frames(path, [written[j] for j in path], root)
            _, solved = self._frames(path, [_quat(pose[j]) for j in path], root)
            for n, c in todo:  # rest⁻¹ solved⁻¹ was rest × target: its turn in the model's frame as it was
                rest = self._rest[c]
                keep = _times(_inverse(rest), _times(_times(_inverse(solved[n]), was[n]), rest))
                self._hang(out, c, _times(keep, _quat(out[c])), hung)
        return out

    def _hang(self, out: np.ndarray, joint: int, turn: Quat, hung: set[int]) -> None:
        """Gives ``joint`` of a limb hung off a grab's way the ``turn`` that keeps it as it hung, into its box here
        (Clearance holds the limb out of the body from where it is); what its box stops (a collarbone's narrow box
        against the chest's lean) the joints hung on it take, into theirs, so the limb below hangs as it did."""
        limits, rows_of = self.limits, self._rows
        todo = [(joint, turn)]
        while todo:
            j, want = todo.pop()
            row = rows_of.get(j)
            got = want if row is None or limits is None else limits.clamp_turn(want, row)
            out[j] = got
            hung.add(j)
            if got == want:
                continue
            left = _times(_inverse(got), want)  # the rest of the turn, in the joint's frame as it is turned
            for c in self._hung_on(j):
                if c not in hung:  # rest⁻¹ left rest × target: the child's frame where the joint's turned would be
                    rest = self._rest[c]
                    todo.append((c, _times(_inverse(rest), _times(_times(left, rest), _quat(out[c])))))

    def _hung_on(self, joint: int) -> list[int]:
        """The humanoid joints the targets turn hung on ``joint``."""
        if joint not in self._below:
            body, humanoid = self.body, KINDS.index("humanoid")
            self._below[joint] = [c for c in np.flatnonzero(body.parents == joint).tolist()
                                  if c in self._turned and body.kind[c] == humanoid]
        return self._below[joint]

    @property
    def turning(self) -> bool:
        """A grab's turns are kept (it held in the tick before)."""
        return bool(self._turns)

    def reached(self, targets: np.ndarray, root_at: np.ndarray, joint: int, point: np.ndarray) -> np.ndarray:
        """Where ``point`` (in ``joint``'s frame) is in the model's frame with the joints at ``targets``."""
        path = self._chain(joint).path
        at, turn = self._frames(path, [_quat(targets[j]) for j in path], _vec(root_at.tolist()))
        return np.array(_plus(at[-1], _turned(turn[-1], _vec(point.tolist()))))


class MujocoLeg(NamedTuple):
    """A leg of ``Ground.legs`` as ``Solver`` turns it in MuJoCo's arrays."""
    root: int  # the row of the leg's root in the mocap bodies
    up: int  # the body of the hip's parent
    hip: int  # the bodies of the hip, the knee and the foot
    knee: int
    foot: int
    hip_at: int  # where the hip's, the knee's and the foot's rotations (w x y z) are in qpos; -1: the foot has no joint
    knee_at: int
    foot_at: int
    hip_rest: Quat  # the rest rotations of the hip, the knee and the foot in their parents' frames
    knee_rest: Quat
    foot_rest: Quat
    hinge: Vec  # the knee's hinge in the hip's frame


class Grabs(NamedTuple):
    """An entity's grabs (``JointGrabs``), slot by slot: the joint (-1: none), the point held (metres in the joint's
    frame) and where the finger holding it is (the model's frame)."""
    joints: np.ndarray
    points: np.ndarray
    to: np.ndarray


class Press(NamedTuple):
    """A force with a point (``JointForces`` with ``at``) as its dent takes it: its slot, its joint, its point (the
    model's frame, then the joint's), the newtons given and the newtons that move the joint (``Solver.bounded``)."""
    slot: int
    joint: int
    point: np.ndarray
    given: float
    moved: float


class Solver:
    """One entity's body in MuJoCo, and the time it has not solved yet."""

    def __init__(self, body: Body, hz: float):
        # the extra "physics" (mujoco-core; ArticulationSystem checks it is there). Its compiled modules have no stubs,
        # so the checker cannot see these names of its documented API
        from mujoco import (
            MjData,  # pyright: ignore[reportAttributeAccessIssue]
            MjModel,  # pyright: ignore[reportAttributeAccessIssue]
            mj_forward,  # pyright: ignore[reportAttributeAccessIssue]
            mj_kinematics,  # pyright: ignore[reportAttributeAccessIssue]
            mj_name2id,  # pyright: ignore[reportAttributeAccessIssue]
            mj_step,  # pyright: ignore[reportAttributeAccessIssue]
            mjtObj,  # pyright: ignore[reportAttributeAccessIssue]
        )

        self._mj_step = mj_step
        self._mj_kinematics = mj_kinematics
        self.body = body
        self.model = MjModel.from_xml_string(body.mjcf(1.0 / hz))
        self.h = float(self.model.opt.timestep)  # the step as the model has it (its MJCF writes 9 digits)
        self.data = MjData(self.model)
        mj_forward(self.model, self.data)  # the frames at rest, before the first step (where a force acts)
        self._posed = MjData(self.model)  # the frames of the pose given (pose_frames), apart from the solved state
        joints = [mj_name2id(self.model, mjtObj.mjOBJ_JOINT, f"j{i}") for i in body.moving]
        self.qpos = np.array([self.model.jnt_qposadr[j] for j in joints], dtype=np.int64).reshape(-1, 1) + np.arange(4)
        self.bodies = np.array([mj_name2id(self.model, mjtObj.mjOBJ_BODY, f"b{i}") for i in range(body.size)],
                               dtype=np.int64)
        # where each joint's position (x y z) and rotation (x y z w) are in MuJoCo's flat arrays xpos and xquat
        self._xpos_at = (self.bodies[:, None] * 3 + np.arange(3)).ravel()
        self._xquat_at = (self.bodies[:, None] * 4 + np.array(WXYZ_TO_XYZW)).ravel()
        self._mocap = np.array([self.model.body_mocapid[self.bodies[r]] for r in body.roots], dtype=np.int64)
        self.driven = np.zeros((body.size, 4))
        self.driven[:, 3] = 1.0  # the targets the joints are driven toward, turned toward the written ones (max_turn)
        self._torqued = False  # torques were applied in the tick before
        self.limits = body.limits if body.limits is not None and len(body.limits) else None
        if self.limits is not None:  # where the limited joints' rotations and angular velocities are in qpos and qvel
            limited = [mj_name2id(self.model, mjtObj.mjOBJ_JOINT, f"j{i}") for i in self.limits.joints]
            self._limit_qpos = np.array([self.model.jnt_qposadr[j] for j in limited], dtype=np.int64)[:, None] \
                + np.arange(4)
            self._limit_dof = np.array([self.model.jnt_dofadr[j] for j in limited], dtype=np.int64)[:, None] \
                + np.arange(3)
        self.clear = Clearance(body, hz, self.bodies, self.qpos) \
            if body.contact_pairs and body.contact_chains and body.clearance is not None else None
        # while a grab is held: the clearance of the targets as written (without the grab's turns), its turns going on
        # as with no grab; the grab let go, ``clear`` takes them (see advance)
        self._clear_written = Clearance(body, hz, self.bodies, self.qpos) if self.clear is not None else None
        self._grabbing = False
        self.ground = Ground(body) if len(body.ground) else None
        self._plants = [] if self.ground is None else \
            [mj_name2id(self.model, mjtObj.mjOBJ_EQUALITY, f"plant{leg[0]}") for leg in self.ground.legs]
        self._legs = [] if self.ground is None else [self._leg(leg, joints) for leg in self.ground.legs]
        self.reach = GrabReach(body, self.limits)
        # slot -> (the joint grabbed, its point's bytes, the joint it is held on, the point in that joint's frame)
        self._held_on: dict[int, tuple[int, bytes, int, np.ndarray]] = {}
        self._root_places = body.offsets[body.roots]  # the roots' rest places (the mocap bodies' with no offset)
        self.held = 0  # the joints a step took out of their limits and that were put back on their edge
        self.resets = 0  # the ticks in which MuJoCo found a bad acceleration and put the body back at rest
        self._pose = self._solved()

    def weigh(self, part: np.ndarray) -> None:
        """Let each joint's body feel ``part`` (0..1, one per joint) more of its weight than its kind gives it, the sum
        held to 1, from the next step on (MuJoCo's gravcomp takes the rest away); 0 everywhere is the kind's own."""
        felt = self.body.gravity + part  # a new array of f64: the kind's part and the part more
        np.minimum(felt, 1.0, out=felt)  # np.clip of a small array takes about twice as long
        np.maximum(felt, 0.0, out=felt)
        np.subtract(1.0, felt, out=felt)  # what gravcomp takes away
        self.model.body_gravcomp[self.bodies] = felt

    def advance(self, dt: float, targets: np.ndarray, forces: np.ndarray, max_steps: int,
                torques: np.ndarray | None = None, max_turn: float = 0.0, grabs: Grabs | None = None) -> int:
        """Solve ``dt`` seconds toward ``targets`` (size × 4), pushed by ``forces`` and turned by
        ``torques`` (size × 3, about each body's center), the points of ``grabs`` brought toward their fingers. Returns
        the steps taken. The joints are driven toward
        ``targets`` turned to at most ``max_turn`` radians per second (0: at once). A constrained joint's body is driven
        toward its last constrained rotation instead. With ``Clearance``, the targets are first held out of the bodies
        they are paired with. A grab turns the targets of the joints above it toward its finger (``GrabReach``)
        before that. The finger is taken at most ``GRAB_REACH`` from the point."""
        targets = unit_rotations(targets)
        moved_from: tuple[np.ndarray, np.ndarray] | None = None  # the roots' places and turns before this tick's
        if self.ground is not None:
            positions, rotations = self.frames()
            targets = self.ground.place(targets, positions, rotations, self.root(), dt)
            for n, (plant, goal) in enumerate(zip(self._plants, self.ground.goals)):
                held = self.ground.hold[n] >= 1.0
                self.data.eq_active[plant] = goal is not None and held
                if goal is not None and held:  # body1 is the world: the weld's relative pose is the foot's
                    x, y, z, w = self.ground.turns[n]
                    self.model.eq_data[plant, 3:10] = (*goal, w, x, y, z)
            moved_from = self.data.mocap_pos[self._mocap].copy(), self.data.mocap_quat[self._mocap].copy()
            self.data.mocap_pos[self._mocap] = self._root_places + self.ground.offset
        held = self._held(grabs)
        if self.clear is not None and self._clear_written is not None:
            # a target held out of a body on one side or the other stays on the side it came from (Clearance), so the
            # grab's turns would decide where the limb rests after it: the clearance of the targets as written goes on
            # meanwhile, and the grab let go, the limb is held out where it would be had it not been grabbed
            # (stepped each tick as the clearance is with no grab: stepped each 6 ticks, it held a waving hand let
            # go behind the hips again)
            if held and not self._grabbing:
                self._clear_written.take(self.clear)
            elif not held and self._grabbing:
                self.clear.take(self._clear_written)
            if held:
                self._clear_written.hold(targets, self._pose, dt, max_steps)
            self._grabbing = bool(held)
        if held or self.reach.turning:
            targets = self.reach.aim(targets, self._pose, self.root(), held)
        if self.clear is not None:
            targets = self.clear.hold(targets, self._pose, dt, max_steps)
        if max_turn > 0.0:
            targets = turn_toward(self.driven, targets, max_turn * max(float(dt), 0.0))
        if self.limits is not None:
            targets[self.limits.joints] = self.limits.clamp(targets[self.limits.joints])[0]
        self.driven = targets.copy()
        targets[self.body.constrained] = self._pose[self.body.constrained]
        self.model.qpos_spring[self.qpos] = targets[self.body.moving][:, XYZW_TO_WXYZ]
        roots = self.body.roots
        self.data.mocap_quat[self._mocap] = quat_mul(self.body.rest[roots], targets[roots])[:, XYZW_TO_WXYZ]
        self.data.xfrc_applied[self.bodies, :3] = forces
        if torques is not None or self._torqued:  # the torques of the tick before are taken off
            self.data.xfrc_applied[self.bodies, 3:] = 0.0 if torques is None else torques
            self._torqued = torques is not None
        # the tick's time in equal steps of at most h: in steps of h with the rest carried on, a world that ticks
        # slower than hz solved one step in one tick and two in the next, and the solved body, given the tick's time,
        # moved by one step's time or two
        seconds = max(float(dt), 0.0)
        steps = min(int(np.ceil(seconds / self.h - 1e-9)), max_steps) if seconds > 0.0 else 0
        step = seconds / steps if steps else self.h
        if step > self.h * (1.0 - 1e-6):  # a tick of about 1 / hz: the model's own step, as it was built
            step = self.h
        self.model.opt.timestep = step
        if steps and moved_from is not None:
            self._keep_held_feet(*moved_from)
        until = self.data.time + (steps - 0.5) * step
        for _ in range(steps):
            self._mj_step(self.model, self.data)
            if self.limits is not None:
                self._hold_limits(self.limits)
        if steps and self.data.time < until:  # MuJoCo put the body back at rest (and its time back to 0)
            self.resets += 1
        if steps:
            self._pose = self._solved()
        return steps

    def _held(self, grabs: Grabs | None) -> list[tuple[int, int, np.ndarray, np.ndarray]]:
        """The grabs of joints of the body: (slot, joint, point in its frame, finger within reach). A point of a joint
        a node constraint swings is held on the joint it follows (``Body.follows``), fixed in that joint's frame where
        it was when the grab took it: the grab turns the joints above the one that swings it (a twist bone or a sleeve
        under the shoulder, swung by the upper arm, swings the arm), not only those above the constrained joint in the
        joints' tree. Taken again at each tick from where the constrained joint is, the point drifted in the frame it is
        held on as the constraint turned the joint otherwise than that frame, and the turns the grab keeps ran on
        (the arm turned 150° for a finger 9 cm off)."""
        held: list[tuple[int, int, np.ndarray, np.ndarray]] = []
        if grabs is None:
            self._held_on.clear()
            return held
        follows = self.body.follows
        taken: dict[int, tuple[int, bytes, int, np.ndarray]] = {}
        for slot, joint in enumerate(grabs.joints[:MAX_GRABS].tolist()):
            if 0 <= joint < self.body.size:
                point = grabs.points[slot]
                on = int(follows[joint])
                if on != joint:
                    key = point.tobytes()
                    was = self._held_on.get(slot)
                    if was is None or was[0] != joint or was[1] != key:  # a new grab: where its point is now
                        body, at = int(self.bodies[on]), self._point(int(self.bodies[joint]), point)
                        was = (joint, key, on, self.data.xmat[body].reshape(3, 3).T @ (at - self.data.xpos[body]))
                    taken[slot] = was
                    point = was[3]
                held.append((slot, on, point, self._finger(self._point(int(self.bodies[on]), point), grabs.to[slot])))
        self._held_on = taken
        return held

    def _point(self, body: int, point: np.ndarray) -> np.ndarray:
        """Where ``point`` (in MuJoCo's ``body``'s frame) is in the model's frame."""
        return self.data.xpos[body] + self.data.xmat[body].reshape(3, 3) @ point

    def _finger(self, at: np.ndarray, to: np.ndarray) -> np.ndarray:
        """``to``, or the point on the way to it ``GRAB_REACH`` from ``at`` (the point held, the model's frame)."""
        way = to - at
        far = float(np.linalg.norm(way))
        return to if far <= GRAB_REACH else at + way * (GRAB_REACH / far)

    def _leg(self, leg: tuple[int, int, int, Vec, list[int]], joints: list[int]) -> MujocoLeg:
        """A leg of ``Ground.legs`` (``joints``: MuJoCo's joint of each of ``Body.moving``)."""
        foot, knee, hip, axis, _ = leg
        body, root = self.body, hip
        while body.parents[root] >= 0:
            root = int(body.parents[root])
        moving = body.moving.tolist()
        at = {j: int(self.model.jnt_qposadr[joints[moving.index(j)]]) for j in (hip, knee, foot) if j in moving}
        up, hip_body, knee_body, foot_body = (int(self.bodies[j]) for j in (body.parents[hip], hip, knee, foot))
        return MujocoLeg(body.roots.tolist().index(root), up, hip_body, knee_body, foot_body, at[hip], at[knee],
                         at.get(foot, -1), _quat(body.rest[hip]), _quat(body.rest[knee]), _quat(body.rest[foot]), axis)

    def _keep_held_feet(self, places: np.ndarray, turns: np.ndarray) -> None:
        """Turn each leg whose foot is held (its weld is on) so the foot is where it was before the roots were moved
        (``places`` and ``turns``: the mocap bodies' before, w x y z). The roots are kinematic and move at once, so the
        legs, still as they were, would carry the feet with them, and the welds would take them back only in the steps:
        the feet slid in the ticks in which the hips start and stop moving."""
        held = [n for n, plant in enumerate(self._plants) if self.data.eq_active[plant]]
        if not held:
            return
        self._mj_kinematics(self.model, self.data)  # the frames with the roots moved and the joints as they are
        xpos, xquat, qpos = self.data.xpos, self.data.xquat, self.data.qpos
        now_at, now_turn = self.data.mocap_pos[self._mocap].tolist(), self.data.mocap_quat[self._mocap].tolist()
        was_at, was_turn = places.tolist(), turns.tolist()
        for n in held:
            leg = self._legs[n]
            back = _times(_wxyz(was_turn[leg.root]), _inverse(_wxyz(now_turn[leg.root])))  # the roots' move, undone
            if abs(back[3]) > 1.0 - 1e-12 and was_at[leg.root] == now_at[leg.root]:
                continue
            f = _vec(xpos[leg.foot].tolist())
            goal = _plus(_vec(was_at[leg.root]), _turned(back, _minus(f, _vec(now_at[leg.root]))))
            h = _vec(xpos[leg.hip].tolist())
            swing = _arc(_minus(f, h), _minus(goal, h))  # the leg about the hip, the knee as it is (a straight
            hip_world = _times(swing, _wxyz(xquat[leg.hip].tolist()))  # knee would snap to a small change of length)
            knee_world = _times(swing, _wxyz(xquat[leg.knee].tolist()))
            foot_world = _times(back, _wxyz(xquat[leg.foot].tolist()))
            for adr, local in (
                    (leg.hip_at, _times(_inverse(leg.hip_rest),
                                        _times(_inverse(_wxyz(xquat[leg.up].tolist())), hip_world))),
                    (leg.foot_at, _times(_inverse(leg.foot_rest), _times(_inverse(knee_world), foot_world)))):
                if adr >= 0:
                    x, y, z, w = local
                    qpos[adr:adr + 4] = (w, x, y, z)

    def _hold_limits(self, limits: JointLimits) -> None:
        """Put the joints the step took out of their limits back on the edge, and stop them turning further out."""
        held, outside, side = limits.clamp(self.data.qpos[self._limit_qpos][:, WXYZ_TO_XYZW])
        if outside.any():
            rows = np.flatnonzero(outside)
            self.data.qpos[self._limit_qpos[rows]] = held[rows][:, XYZW_TO_WXYZ]
            dofs = self._limit_dof[rows]
            self.data.qvel[dofs] = limits.without_outward(rows, held[rows], side[rows], self.data.qvel[dofs])
            self.held += len(rows)

    def torque_at(self, joint: int, point: np.ndarray, force: np.ndarray) -> np.ndarray:
        """The torque about the center of ``joint``'s body of ``force`` acting at ``point`` (the model's frame)."""
        return np.cross(point - self.data.xipos[self.bodies[joint]], force)

    def center(self, joint: int) -> np.ndarray:
        """The center of ``joint``'s body (the model's frame), where a force without a point acts."""
        return self.data.xipos[self.bodies[joint]].copy()

    def bounded(self, joint: int, point: np.ndarray, force: np.ndarray, max_bend: float) -> np.ndarray:
        """``force`` at ``point`` scaled down so that its torque on ``joint`` and on each joint above it holds that
        joint at most ``max_bend`` radians from its target (its stiffness × the bend); 0: as given."""
        if max_bend <= 0.0:
            return force
        scale, at, body = 1.0, joint, self.body
        while at >= 0:
            if body.jointed[at]:
                torque = float(np.linalg.norm(np.cross(point - self.data.xpos[self.bodies[at]], force)))
                if torque > 0.0:
                    scale = min(scale, float(body.kp[at]) * max_bend / torque)
            at = int(body.parents[at])
        return force * scale

    def frames(self) -> tuple[np.ndarray, np.ndarray]:
        """Each joint's position (size × 3) and rotation (size × 4, x y z w) in the model's frame, after the last step."""
        return (self.data.xpos.ravel().take(self._xpos_at).reshape(-1, 3),
                self.data.xquat.ravel().take(self._xquat_at).reshape(-1, 4))

    def pose_frames(self) -> tuple[np.ndarray, np.ndarray]:
        """Each joint's position (size × 3) and rotation (size × 4, x y z w) in the model's frame in the pose ``pose``
        and ``root`` give, as a page draws them. Not ``frames``: MuJoCo's frames after a step are those of the state
        before its last step (a finger in a quick move 1.5 cm and 3° behind at 60 Hz), and a constrained joint's body
        is only driven toward its constrained rotation (a twist bone 10° off it, a sleeve under it 2 cm). Taken on data
        of its own, so the solved state (what the next tick starts from) is as it was."""
        posed = self._posed
        posed.qpos[:] = self.data.qpos
        posed.qpos[self.qpos] = self._pose[self.body.moving][:, XYZW_TO_WXYZ]
        posed.mocap_pos[:] = self.data.mocap_pos
        posed.mocap_quat[:] = self.data.mocap_quat
        self._mj_kinematics(self.model, posed)
        return (posed.xpos.ravel().take(self._xpos_at).reshape(-1, 3),
                posed.xquat.ravel().take(self._xquat_at).reshape(-1, 4))

    def root(self) -> np.ndarray:
        """Metres the root joints stand off their rest places in the model's frame (``Ground``; 0 without it)."""
        return np.zeros(3) if self.ground is None else self.ground.offset.copy()

    def pose(self) -> np.ndarray:
        """The rotation of each joint relative to its rest rotation (size × 4, x y z w), its constraint's for a
        constrained joint; its target for a root (turned toward it as ``max_turn`` lets)."""
        return self._pose.copy()

    def _solved(self) -> np.ndarray:
        out = np.zeros((self.body.size, 4))
        out[:, 3] = 1.0
        out[self.body.moving] = self.data.qpos[self.qpos][:, WXYZ_TO_XYZW]
        out[self.body.roots] = self.driven[self.body.roots]
        if len(self.body.constraints):
            given = self.body.constraints.apply(out.tolist())
            out[self.body.constrained] = [given[j] for j in self.body.constraints.joints]
        return out


Played = tuple[str, float, float, int]  # a clip as an Animator plays it: its name, t0, speed and flags


@dataclass
class Playing:
    """The clip an entity's Animator plays (as last seen), and the one its targets fade from since ``since``."""
    now: Played
    before: Played | None
    since: float


@dataclass(frozen=True)
class ClipJoints:
    """A clip's joint tracks on a body, made once: whether the clip has any, the body's joints they turn, those joints'
    rest rotations in the model's frame and the tracks to sample together (``anim.TrackStack``), row for row."""
    clip: Clip
    any: bool
    rows: np.ndarray
    rest: np.ndarray
    tracks: TrackStack


def model_file(ctx, model: int) -> Path:
    """The file of model ``model`` of the resource table (``model_defs``): the first of its paths in the world's data
    folder that is there (``datafiles.resolve``); KeyError for a world with no data folder."""
    if ctx.data_dir is None:
        raise KeyError("the world has no data folder")
    return Path(datafiles.resolve(ctx.data_dir, ctx.resources["model_defs"][model]["file"], MODEL_SUFFIXES))


class ArticulationSystem(SystemNode):
    """Solve the joints of the Articulated entities as one body: targets, forces, gravity and springs (MuJoCo)"""

    NODE_TYPE = "Articulation"
    PHASES = (PHASE_UPDATE,)
    COMPONENTS: ClassVar[dict] = {"Articulated": ARTICULATED, "JointTargets": JOINT_TARGETS,
                                  "JointForces": JOINT_FORCES, "JointPose": JOINT_POSE,
                                  "JointCapsules": JOINT_CAPSULES, "Dents": DENTS, "JointGrabs": JOINT_GRABS,
                                  "JointGravity": JOINT_GRAVITY}
    PROPERTIES: ClassVar[dict] = {
        "hz": {"description": "Steps of the solver per second of the world", "data_type": "f64",
               "default_value": 60.0},
        "max_steps": {"description": "Most steps in one tick (the time beyond is dropped)", "data_type": "i32",
                      "default_value": 4},
        "max_turn": {"description": "Most radians per second a joint's target turns toward the one written (0: at once)",
                     "data_type": "f64", "default_value": 4.0},
        "max_bend": {"description": "Most radians a force holds a joint from its target: a force on a light body is "
                                    "scaled down to it (0: as given)", "data_type": "f64", "default_value": 0.5},
        "fade": {"description": "Seconds the joint targets fade from the clip played before when an Animator changes "
                                "its clip or t0 (0: at once)", "data_type": "f64", "default_value": 0.0},
    }

    def __init__(self, name: str):
        super().__init__(name)
        self.hz = 60.0
        self.max_steps = 4
        self.max_turn = 4.0
        self.max_bend = 0.5
        self.fade = 0.0
        self._solvers: dict[tuple[int, int, int], tuple[int, Solver]] = {}  # (world, epoch, id) -> (model, solver)
        self._playing: dict[tuple[int, int, int], Playing] = {}  # (world, epoch, id) -> the clip its Animator plays
        self._bodies: dict[tuple[int, int], Body | None] = {}  # (world, model) -> its body; None: it cannot be read
        self._clip_joints: dict[tuple[str, Body], ClipJoints] = {}  # (clip name, body) -> its joint tracks on the body
        self._read_at: tuple[int, int, int] = (0, 0, -1)  # the world, epoch and resources_rev the bodies were read at

    def set_properties(self, properties: dict[str, PropertyDataType]):
        hz = float(properties.get("hz", self.hz))  # type: ignore[arg-type]  # a property of data_type f64
        max_steps = int(properties.get("max_steps", self.max_steps))  # type: ignore[arg-type]  # data_type i32
        max_turn = float(properties.get("max_turn", self.max_turn))  # type: ignore[arg-type]  # data_type f64
        max_bend = float(properties.get("max_bend", self.max_bend))  # type: ignore[arg-type]  # data_type f64
        fade = float(properties.get("fade", self.fade))  # type: ignore[arg-type]  # data_type f64
        if not (hz > 0 and max_steps >= 1 and max_turn >= 0 and max_bend >= 0 and fade >= 0):
            raise ValueError("hz must be above 0, max_steps 1 or more, max_turn, max_bend and fade 0 or more")
        self.properties.update(properties)
        if hz != self.hz:
            self._solvers.clear()  # their step length changes
        self.hz, self.max_steps, self.max_turn, self.max_bend, self.fade = hz, max_steps, max_turn, max_bend, fade
        if self.parent_graph is not None:
            self.parent_graph.notify_properties_changed(self)

    def _body(self, ctx, model: int) -> Body | None:
        """The body of the model ``model`` of the resource table (read once per reading of the table)."""
        key = (ctx.world_id, model)
        if key in self._bodies:
            return self._bodies[key]
        body = None
        names, defs = ctx.resources.get("models", []), ctx.resources.get("model_defs", [])
        if not 0 <= model < len(defs):
            self._warn_once(f"model {model}", "the resource table has no model %d (models: %d)", model, len(names))
        elif ctx.data_dir is None:
            self._warn_once("data_dir", "the world has no data folder to read models from")
        else:
            try:
                values = BodyValues.read(defs[model])
                table = read_joint_table(model_file(ctx, model), values.springs)
                if not 1 <= len(table) <= MAX_JOINTS:
                    raise ValueError(f"it has {len(table)} joints (1..{MAX_JOINTS} are solved)")
                body = Body(table, values)
            except (OSError, ValueError, KeyError) as e:
                self._warn_once(f"model {model}", "model %r is not solved: %s", names[model], e)
        self._bodies[key] = body
        return body

    def run(self, world, ctx):
        try:
            import mujoco  # noqa: F401  # only whether it is there; Solver uses it
        except ImportError:
            self._warn_once("mujoco", "MuJoCo is not installed: install nonoha-game-engine[physics] (mujoco-core)")
            return
        at = (ctx.world_id, ctx.epoch, ctx.resources_rev)
        if at != self._read_at:  # another run, or the table read again: bodies and solvers are made again
            self._read_at = at
            self._bodies.clear()
            self._clip_joints.clear()
            self._solvers.clear()
            self._playing.clear()
        rows = world.view("Articulated", "JointTargets", "JointPose")
        ids = world.ids(rows)
        models = world.col("Articulated", "model")
        targets, pose, count = world.col("JointTargets", "rot"), world.col("JointPose", "rot"), world.col("JointPose", "count")
        forced = world.has("JointForces")
        grabbed = world.has("JointGrabs")
        weighed = world.has("JointGravity")
        animated = world.has("Animator") if "Animator" in world.types else None
        turned = world.has("JointTurns") if "JointTurns" in world.types else None
        force_joint, force_value = world.col("JointForces", "joint"), world.col("JointForces", "force")
        alive = set()
        for row, entity in zip(rows.tolist(), ids.tolist()):
            key = (ctx.world_id, ctx.epoch, entity)
            model = int(models[row])
            held = self._solvers.get(key)
            if held is None or held[0] != model:
                body = self._body(ctx, model)
                if body is None:
                    continue
                held = self._solvers[key] = (model, Solver(body, self.hz))
                for name in ("JointCapsules", "Dents"):
                    world.add(entity, name)  # their defaults: no dent
                self._capsule_shapes(world, row, body)
            solver = held[1]
            n = solver.body.size
            if animated is not None and animated[row]:
                self._clip_targets(world, ctx, key, row, solver.body, targets)
            forces, torques = np.zeros((n, 3)), None
            presses: list[Press] = []
            if forced[row]:
                force_at, force_point = world.col("JointForces", "at"), world.col("JointForces", "point")
                for slot, joint in enumerate(force_joint[row].tolist()):
                    if not 0 <= joint < n:
                        continue
                    at_point = bool(force_at[row, slot])
                    point = force_point[row, slot].astype(np.float64) if at_point else solver.center(joint)
                    given = force_value[row, slot].astype(np.float64)
                    value = solver.bounded(joint, point, given, self.max_bend)
                    forces[joint] += value
                    if at_point:
                        torques = np.zeros((n, 3)) if torques is None else torques
                        torques[joint] += solver.torque_at(joint, point, value)
                        presses.append(Press(slot, joint, point, float(np.linalg.norm(given)),
                                             float(np.linalg.norm(value))))
            if presses:  # a point of the pose the tick starts from (a line's): that point of its joint, though it moves
                start_at, start_turn = solver.pose_frames()
                presses = [p._replace(point=quat_rotate(start_turn[p.joint] * CONJUGATE, p.point - start_at[p.joint]))
                           for p in presses]
            goal = targets[row, :n]
            if turned is not None and turned[row]:  # a turn on top of the target (gaze.GazeSystem)
                goal = quat_mul(unit_rotations(goal), unit_rotations(world.col("JointTurns", "rot")[row, :n]))
            resets = solver.resets
            grabs = Grabs(world.col("JointGrabs", "joint")[row].astype(np.int64),
                          world.col("JointGrabs", "point")[row].astype(np.float64),
                          world.col("JointGrabs", "to")[row].astype(np.float64)) if grabbed[row] else None
            if weighed[row]:
                solver.weigh(world.col("JointGravity", "part")[row, :n])
            steps = solver.advance(ctx.dt, goal, forces, self.max_steps, torques, self.max_turn, grabs)
            if solver.resets != resets and solver.resets & (solver.resets - 1) == 0:  # 1, 2, 4, 8, ...
                self._warn_once(f"resets {key} {solver.resets}", "the body of entity %d went unstable and was put "
                                "back at rest (%d times)", entity, solver.resets)
            pose[row, :n] = solver.pose()
            pose[row, n:] = 0.0
            world.col("JointPose", "root")[row] = solver.root()
            count[row] = n
            positions, rotations = solver.pose_frames()  # what the pages draw: a line is tested on it
            self._capsules(world, row, solver.body, positions, rotations, ctx.now)
            self._dents(world, row, solver.body, presses, grabs, steps * solver.h)
            alive.add(key)
        for key in [k for k in self._solvers if k not in alive]:
            del self._solvers[key]
        for key in [k for k in self._playing if k not in alive]:
            del self._playing[key]

    @staticmethod
    def _capsule_shapes(world, row: int, body: Body) -> None:
        """Write what does not move of the entity's capsules (when its solver is made): each capsule's line and
        section in its joint's frame (turned only when a line is tested), radius, and whether it may be touched."""
        n = body.size
        world.col("JointCapsules", "tip")[row, :n] = body.touch_tip
        world.col("JointCapsules", "base")[row, :n] = body.touch_base
        world.col("JointCapsules", "across")[row, :n] = body.touch_across
        world.col("JointCapsules", "thin")[row, :n] = body.touch_thin
        world.col("JointCapsules", "radius")[row, :n] = body.touch_radius
        world.col("JointCapsules", "touch")[row, :n] = body.touch_body
        world.col("JointCapsules", "touch")[row, n:] = 0
        world.col("JointCapsules", "count")[row] = n

    @staticmethod
    def _capsules(world, row: int, body: Body, positions: np.ndarray, rotations: np.ndarray, seconds: float) -> None:
        """Write the joints' frames of the entity's capsules (what ``touch.RayHitSystem`` tests), in the model's frame,
        and the world's time of the pose they are of."""
        world.col("JointCapsules", "a")[row, :body.size] = positions
        world.col("JointCapsules", "rot")[row, :body.size] = rotations
        world.col("JointCapsules", "time")[row] = seconds

    @staticmethod
    def _dents(world, row: int, body: Body, presses: list[Press], grabs: Grabs | None, seconds: float) -> None:
        """Drive each dent toward the depth of its press or grab (or back to 0) for the seconds solved; the point of a
        press and of a grab is in its joint's frame. Over a bone the skin takes the press's newtons as given (the bone
        holds it up, however light the joint the skin rides on); with no bone under it (a spring: hair, a hem), the
        newtons that move the joint (``Solver.bounded``): a light strand gives way and is hardly pressed."""
        joint = world.col("Dents", "joint")[row]
        held = [] if grabs is None else [(MAX_FORCES + g, j, grabs.points[g])
                                         for g, j in enumerate(grabs.joints[:MAX_GRABS].tolist()) if 0 <= j < body.size]
        if not presses and not held and not (joint >= 0).any():
            return  # no dent: nothing moves
        point = world.col("Dents", "point")[row]
        depth, speed = world.col("Dents", "depth")[row], world.col("Dents", "speed")[row]
        values = body.dent
        target = np.zeros(MAX_DENTS)
        bone = np.full(MAX_DENTS, np.inf)  # how deep the flesh lets each pressed dent go (inf: no bone under it)
        radius = world.col("Dents", "radius")[row]
        for slot, j, at, given, moved in presses:
            joint[slot], point[slot] = j, at
            flesh = body.flesh_at(j, at)
            newtons = given if math.isfinite(flesh) else moved
            radius[slot] = min(values["radius"], values["tip"] + flesh)
            bone[slot] = values["share"] * flesh
            target[slot] = min(newtons * values["per_newton"], values["most"], bone[slot])
        for slot, j, at in held:  # the point a grab holds is in its joint's frame already
            joint[slot], point[slot] = j, at
            flesh = body.flesh_at(j, np.asarray(at))
            radius[slot] = min(values["radius"], values["tip"] + flesh)
            bone[slot] = values["share"] * flesh
            target[slot] = min(values["grip"], bone[slot])
        omega = 2.0 * np.pi * values["hz"]
        steps = max(1, int(np.ceil(seconds * values["hz"] * 20.0))) if seconds > 0 else 0
        for _ in range(steps):  # semi-implicit Euler in steps of 1/20 of the spring's period
            h = seconds / steps
            speed += h * (omega**2 * (target - depth) - 2.0 * values["damping"] * omega * speed)
            depth += h * speed
            stopped = depth > bone  # the flesh stops it: no deeper, and it no longer sinks
            depth[stopped], speed[stopped] = bone[stopped], np.minimum(speed[stopped], 0.0)
        pressed = np.zeros(MAX_DENTS, dtype=bool)
        pressed[[p.slot for p in presses] + [slot for slot, *_ in held]] = True
        world.col("Dents", "pressed")[row] = pressed
        rest = ~pressed & (np.abs(depth) < 1e-4) & (np.abs(speed) < 1e-3)
        joint[rest], depth[rest], speed[rest] = -1, 0.0, 0.0

    def _clip_targets(self, world, ctx, key: tuple[int, int, int], row: int, body: Body, targets: np.ndarray) -> None:
        """Write the joint tracks of the clip the entity's ``Animator`` plays to its targets (see ``anim``), faded from
        the clip played before for ``fade`` seconds after the clip or its t0 changes (see the head of this module)."""
        if not ctx.running:
            return
        number = int(world.col("Animator", "clip")[row])
        names = ctx.resources.get("anims") or []
        name = names[number] if 0 <= number < len(names) and isinstance(names[number], str) else ""
        played: Played = (name, float(world.col("Animator", "t0")[row]), float(world.col("Animator", "speed")[row]),
                          int(world.col("Animator", "flags")[row]))
        held = self._playing.get(key)
        if held is None or held.now != played:
            before = held.now if held is not None and self.fade > 0.0 else None
            held = self._playing[key] = Playing(played, before, ctx.now)
        n = body.size
        kept = targets[row, :n].astype(np.float64)
        if not self._write_clip(ctx, played, body, targets[row, :n], only_while_written=True):
            return
        if held.before is None:
            return
        w = (ctx.now - held.since) / self.fade if self.fade > 0.0 else 1.0
        if w >= 1.0:
            held.before = None
            return
        if self._write_clip(ctx, held.before, body, kept, only_while_written=False):
            w = w * w * (3.0 - 2.0 * w)  # smoothstep: no jump in speed at either end
            targets[row, :n] = blend_rotations(unit_rotations(kept), unit_rotations(targets[row, :n].astype(np.float64)), w)

    def _write_clip(self, ctx, played: Played, body: Body, out: np.ndarray, only_while_written: bool) -> bool:
        """Write the joint tracks of the clip ``played`` at ``ctx.now`` to ``out`` (a row of targets, n × 4); whether it
        wrote. ``only_while_written``: not after a clip without FLAG_LOOP has ended (``anim.clip_times``)."""
        from . import requests  # here: requests -> anim
        name, t0, speed, flags = played
        clip = requests.anim_table(ctx).get(name) if name else None
        if clip is None:  # the AnimationSystem says why
            return False
        joints = self._clip_joints.get((name, body))
        if joints is None or joints.clip is not clip:
            joints = self._clip_joints[(name, body)] = self._joints_of(name, clip, body)
        if not joints.any:
            return False
        u, written = clip_times(ctx.now, ctx.dt, np.array([t0]), np.array([speed]), np.array([flags]), clip.duration)
        if only_while_written and not written[0]:
            return False
        if len(joints.rows):  # sampled and turned to the joints' rest frames together: one at a time, most of a tick
            out[joints.rows] = model_to_rest(joints.rest, joints.tracks.at(float(u[0])).astype(np.float64))
        return True

    def _joints_of(self, name: str, clip: Clip, body: Body) -> ClipJoints:
        """The joint tracks of ``clip`` on the joints of ``body`` (a track naming a joint the body lacks is passed over,
        said once)."""
        tracks = [tr for tr in clip.tracks if tr.joint]
        kept: list[Track] = []
        rows: list[int] = []
        for tr in tracks:
            joint = body.joint_of.get(tr.joint)
            if joint is None:
                self._warn_once(f"clip {name} joint {tr.joint}", "the clip %r names a joint %r the model does not have",
                                name, tr.joint)
                continue
            kept.append(tr)
            rows.append(joint)
        at = np.array(rows, dtype=np.int64)
        return ClipJoints(clip, bool(tracks), at, body.rest_world[at], TrackStack(kept))
