"""glTF 2.0 scene loader for the Lux playground (Python/wgpu).

Loads .glb/.gltf files and produces GPU-ready mesh data, material tables,
node hierarchies, cameras, and lights (via KHR_lights_punctual).

Dependencies:
    pip install pygltflib numpy Pillow
"""

from __future__ import annotations

import base64
import json
import math
import struct
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np


# ===========================================================================
# Data structures
# ===========================================================================

@dataclass
class GltfMesh:
    """GPU-ready mesh data."""
    name: str
    vertex_data: bytes       # interleaved vertex data
    index_data: bytes        # uint32 indices
    num_vertices: int
    num_indices: int
    material_index: int = 0
    has_tangents: bool = False
    vertex_stride: int = 32  # 32 = pos+normal+uv, 48 = pos+normal+uv+tangent
    # All TEXCOORD_n sets present on the primitive: {n: float32 (N,2)}.
    # vertex_data always carries set 0 (zeros if TEXCOORD_0 is absent; gaps are legal in 2.1).
    texcoord_sets: dict = field(default_factory=dict)


@dataclass
class GltfMaterial:
    """PBR material properties."""
    name: str
    base_color: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    metallic: float = 0.0
    roughness: float = 1.0
    emissive: tuple[float, float, float] = (0.0, 0.0, 0.0)
    base_color_texture: Optional[np.ndarray] = None  # RGBA uint8 image
    normal_texture: Optional[np.ndarray] = None
    metallic_roughness_texture: Optional[np.ndarray] = None
    occlusion_texture: Optional[np.ndarray] = None
    emissive_texture: Optional[np.ndarray] = None
    alpha_mode: str = "OPAQUE"
    alpha_cutoff: float = 0.5
    double_sided: bool = False
    extensions: dict = field(default_factory=dict)  # KHR_materials_* extension data
    # texCoord set per texture slot ("base_color", "normal", ...), default 0.
    tex_coords: dict = field(default_factory=dict)


@dataclass
class GltfShape:
    """glTF 2.1 shape (top-level `shapes`). `params` holds the sub-object with spec defaults applied."""
    name: str
    type: str
    params: dict = field(default_factory=dict)
    mesh: int = -1          # glTF mesh index for "mesh"/"convexMesh" shapes (top-level asset only)


@dataclass
class GltfBoundingVolume:
    """node.boundingVolume: a box/sphere shape plus a local TRS (relative to the node)."""
    shape: int
    translation: tuple = (0.0, 0.0, 0.0)
    rotation: tuple = (0.0, 0.0, 0.0, 1.0)   # xyzw
    scale: tuple = (1.0, 1.0, 1.0)


@dataclass
class GltfNode:
    """Scene graph node."""
    name: str
    transform: np.ndarray          # 4x4 local transform
    world_transform: np.ndarray    # 4x4 world transform (computed during traversal)
    mesh_index: int = -1
    material_index: int = -1
    camera_index: int = -1
    light_index: int = -1
    children: list[int] = field(default_factory=list)
    parent: int = -1
    visible: bool = True           # node's own visibility (core 2.1 `visible` AND KHR_node_visibility)
    effective_visible: bool = True # own && all ancestors (computed by flatten_scene)
    bounding_volume: Optional["GltfBoundingVolume"] = None
    external_asset: int = -1       # externalAssets index this node instantiates (-1 = none)


@dataclass
class GltfCamera:
    """Camera parameters."""
    name: str
    type: str = "perspective"  # "perspective" or "orthographic"
    fov_y: float = math.radians(60.0)
    aspect: float = 1.0
    near: float = 0.01
    far: float = 1000.0
    position: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    direction: np.ndarray = field(default_factory=lambda: np.array([0, 0, -1], dtype=np.float32))


@dataclass
class GltfLight:
    """Light source (KHR_lights_punctual compatible)."""
    name: str
    type: str = "directional"  # "directional", "point", "spot"
    color: tuple[float, float, float] = (1.0, 1.0, 1.0)
    intensity: float = 1.0
    range: float = 0.0  # 0 = infinite
    inner_cone_angle: float = 0.0  # spot only
    outer_cone_angle: float = math.pi / 4  # spot only
    # False when every node referencing this light is effectively invisible
    # (own visibility AND all ancestors). Unreferenced lights stay visible.
    visible: bool = True
    position: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    direction: np.ndarray = field(default_factory=lambda: np.array([0, 0, -1], dtype=np.float32))


@dataclass
class GltfScene:
    """Complete loaded scene."""
    meshes: list[GltfMesh] = field(default_factory=list)
    materials: list[GltfMaterial] = field(default_factory=list)
    nodes: list[GltfNode] = field(default_factory=list)
    cameras: list[GltfCamera] = field(default_factory=list)
    lights: list[GltfLight] = field(default_factory=list)
    root_nodes: list[int] = field(default_factory=list)
    # glTF mesh index -> indices into `meshes` (one GltfMesh per primitive)
    mesh_primitives: list = field(default_factory=list)
    min_version: Optional[str] = None
    # Parsed animation channels targeting node `visible` (STEP): list of
    # {"node": int, "times": ndarray, "values": ndarray(bool)}. Parsed only; the
    # playground has no animation playback.
    visibility_animations: list = field(default_factory=list)
    shapes: list = field(default_factory=list)          # GltfShape (top-level asset's `shapes`)
    # uniqueIds: uid -> GltfUniqueId (top-level asset only; each nested asset has its own namespace)
    unique_ids: dict = field(default_factory=dict)
    # number of nodes that instantiated an external asset (all nesting levels)
    external_asset_instances: int = 0


@dataclass
class GltfUniqueId:
    """A resolved `uniqueIds` entry. `obj` is the engine object for nodes (GltfNode), meshes
    (list[GltfMesh], one per primitive), materials, cameras, lights and shapes; otherwise the
    raw JSON value the pointer resolves to."""
    uid: str
    pointer: str
    obj: object = None


@dataclass
class DrawItem:
    """Flat draw list item produced by scene traversal."""
    world_transform: np.ndarray
    mesh_index: int
    material_index: int


# ===========================================================================
# Scene traversal
# ===========================================================================

def flatten_scene(scene: GltfScene) -> list[DrawItem]:
    """Traverse the scene graph and produce a flat draw list sorted by material."""
    items = []

    def _traverse(node_idx: int, parent_world: np.ndarray, parent_visible: bool = True):
        node = scene.nodes[node_idx]
        # Row-vector convention: child_world = child_local @ parent_world
        node.world_transform = node.transform @ parent_world
        node.effective_visible = node.visible and parent_visible

        # Hidden subtrees keep their transforms (lights/cameras still resolve)
        # but contribute no draws.
        if node.mesh_index >= 0 and node.effective_visible:
            if scene.mesh_primitives and node.mesh_index < len(scene.mesh_primitives):
                prim_ids = scene.mesh_primitives[node.mesh_index]
            else:
                prim_ids = [node.mesh_index]
            for mi in prim_ids:
                if not (0 <= mi < len(scene.meshes)):
                    continue
                items.append(DrawItem(
                    world_transform=node.world_transform.copy(),
                    mesh_index=mi,
                    material_index=scene.meshes[mi].material_index,
                ))

        for child_idx in node.children:
            _traverse(child_idx, node.world_transform, node.effective_visible)

    identity = np.eye(4, dtype=np.float32)
    for root_idx in scene.root_nodes:
        _traverse(root_idx, identity, True)

    # Sort by material to minimize pipeline switches
    items.sort(key=lambda d: d.material_index)
    return items


# ===========================================================================
# glTF loading
# ===========================================================================

_MAX_EXTERNAL_ASSET_DEPTH = 32


def load_gltf(path: Path) -> GltfScene:
    """Load a .glb or .gltf file into a GltfScene.

    The container (.gltf JSON, GLBv2, GLBv3) and buffers are resolved by this
    module (see parse_glb / resolve_buffers); pygltflib models the JSON. glTF 2.1
    external assets (`files` / `externalAssets` / `node.externalAsset`) are loaded
    recursively and instantiated under their referencing nodes.
    """
    path = Path(path)
    ctx = _LoadCtx()
    return _load_asset_bytes(path.read_bytes(), _Resolver(path.parent), ctx,
                             key=str(path.resolve()), nested=False)


class _Resolver:
    """Resolves URIs of one asset against its base directory, honoring the
    `aliases` its referencing file declared (aliases are not inherited)."""

    def __init__(self, base_dir: Path, aliases: Optional[dict] = None):
        self.base_dir = Path(base_dir)
        self.aliases = aliases or {}   # uri -> zero-arg callable -> (bytes, base_dir, key) | None

    def read(self, uri: str):
        """-> (bytes, base_dir_of_resource, identity_key) or None when unreadable."""
        if uri.startswith("data:"):
            data = _decode_data_uri(uri)
            if data is None:
                return None
            import hashlib
            return data, self.base_dir, "data:" + hashlib.sha1(data).hexdigest()
        if uri in self.aliases:
            return self.aliases[uri]()
        from urllib.parse import unquote
        f = (self.base_dir / unquote(uri))
        if not f.is_file():
            return None
        return f.read_bytes(), f.parent, str(f.resolve())


class _LoadCtx:
    def __init__(self):
        self.stack: list = []     # identity keys of assets currently being loaded
        self.cache: dict = {}     # identity key -> GltfScene (alias-free nested loads only)


def _load_asset_bytes(raw_bytes: bytes, resolver: "_Resolver", ctx: "_LoadCtx",
                      key: str, nested: bool) -> GltfScene:
    import hashlib
    ident = (key, hashlib.sha1(raw_bytes).hexdigest())
    if ident in ctx.stack:
        chain = " -> ".join(k for k, _ in ctx.stack[ctx.stack.index(ident):] + [ident])
        raise GltfLoadError(f"external asset cycle: {chain}")
    if len(ctx.stack) >= _MAX_EXTERNAL_ASSET_DEPTH:
        raise GltfLoadError("external asset nesting too deep (cycle?)")
    ctx.stack.append(ident)
    try:
        return _load_asset(raw_bytes, resolver, ctx, nested)
    finally:
        ctx.stack.pop()


def _load_asset(raw_bytes: bytes, resolver: "_Resolver", ctx: "_LoadCtx", nested: bool) -> GltfScene:
    try:
        from pygltflib import GLTF2
    except ImportError:
        raise ImportError("pygltflib is required for glTF loading: pip install pygltflib")

    chunks = None
    glb_version = 0
    if raw_bytes[:4] == b"glTF":
        raw, chunks, glb_version = parse_glb(raw_bytes)
    else:
        raw = json.loads(raw_bytes.decode("utf-8"))
    buffers = resolve_buffers(raw, chunks, glb_version, resolver.base_dir, resolver=resolver)
    _validate_21_structure(raw)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        gltf = GLTF2.from_dict(raw)
    gltf._lux_raw = raw
    gltf._lux_buffers = buffers
    gltf._lux_resolver = resolver

    min_version = (raw.get("asset") or {}).get("minVersion")
    gated = version_at_least(min_version, (2, 1))
    gltf._lux_gated = gated
    raw_materials = raw.get("materials") or []
    scene = GltfScene(min_version=min_version)
    scene._parent_buffers = buffers

    # --- Load materials ---
    if gltf.materials:
        for mi, mat in enumerate(gltf.materials):
            rmat = raw_materials[mi] if mi < len(raw_materials) else {}
            gmat = GltfMaterial(name=mat.name or "unnamed")
            gmat.tex_coords = _material_tex_coords(rmat)
            pbr = mat.pbrMetallicRoughness
            if pbr:
                bc = pbr.baseColorFactor or [1, 1, 1, 1]
                gmat.base_color = tuple(bc)
                gmat.metallic = pbr.metallicFactor if pbr.metallicFactor is not None else 0.0
                gmat.roughness = pbr.roughnessFactor if pbr.roughnessFactor is not None else 1.0
            if mat.emissiveFactor:
                gmat.emissive = tuple(mat.emissiveFactor)
            gmat.alpha_mode = mat.alphaMode or "OPAQUE"
            gmat.alpha_cutoff = mat.alphaCutoff if mat.alphaCutoff is not None else 0.5
            gmat.double_sided = mat.doubleSided or False
            # Core 2.1 emissiveStrength (same internal state as the KHR extension)
            if gated and isinstance(rmat.get("emissiveStrength"), (int, float)) \
                    and not isinstance(rmat.get("emissiveStrength"), bool):
                gmat.extensions['emissive_strength'] = {
                    'emissiveStrength': float(rmat["emissiveStrength"]),
                }
            # Load texture images
            if pbr and pbr.baseColorTexture:
                gmat.base_color_texture = _load_texture_image(gltf, pbr.baseColorTexture.index)
            if pbr and pbr.metallicRoughnessTexture:
                gmat.metallic_roughness_texture = _load_texture_image(gltf, pbr.metallicRoughnessTexture.index)
            if mat.normalTexture:
                gmat.normal_texture = _load_texture_image(gltf, mat.normalTexture.index)
            if mat.occlusionTexture:
                gmat.occlusion_texture = _load_texture_image(gltf, mat.occlusionTexture.index)
            if mat.emissiveTexture:
                gmat.emissive_texture = _load_texture_image(gltf, mat.emissiveTexture.index)
            # --- KHR_materials_* extensions ---
            if hasattr(mat, 'extensions') and mat.extensions:
                if isinstance(mat.extensions, dict):
                    ext = mat.extensions
                elif hasattr(mat.extensions, '__dict__'):
                    ext = {k: v for k, v in vars(mat.extensions).items() if v is not None}
                else:
                    ext = {}

                if 'KHR_materials_clearcoat' in ext:
                    cc = ext['KHR_materials_clearcoat']
                    gmat.extensions['clearcoat'] = {
                        'factor': cc.get('clearcoatFactor', 0.0) if isinstance(cc, dict) else getattr(cc, 'clearcoatFactor', 0.0),
                        'roughnessFactor': cc.get('clearcoatRoughnessFactor', 0.0) if isinstance(cc, dict) else getattr(cc, 'clearcoatRoughnessFactor', 0.0),
                    }
                    # Load clearcoat textures if present
                    cc_tex = cc.get('clearcoatTexture', None) if isinstance(cc, dict) else getattr(cc, 'clearcoatTexture', None)
                    if cc_tex is not None:
                        tex_idx = cc_tex.get('index', None) if isinstance(cc_tex, dict) else getattr(cc_tex, 'index', None)
                        if tex_idx is not None:
                            gmat.extensions['clearcoat']['texture'] = _load_texture_image(gltf, tex_idx)
                    cc_rtex = cc.get('clearcoatRoughnessTexture', None) if isinstance(cc, dict) else getattr(cc, 'clearcoatRoughnessTexture', None)
                    if cc_rtex is not None:
                        tex_idx = cc_rtex.get('index', None) if isinstance(cc_rtex, dict) else getattr(cc_rtex, 'index', None)
                        if tex_idx is not None:
                            gmat.extensions['clearcoat']['roughness_texture'] = _load_texture_image(gltf, tex_idx)

                if 'KHR_materials_sheen' in ext:
                    sh = ext['KHR_materials_sheen']
                    gmat.extensions['sheen'] = {
                        'colorFactor': (sh.get('sheenColorFactor', [0,0,0]) if isinstance(sh, dict) else getattr(sh, 'sheenColorFactor', [0,0,0])),
                        'roughnessFactor': (sh.get('sheenRoughnessFactor', 0.0) if isinstance(sh, dict) else getattr(sh, 'sheenRoughnessFactor', 0.0)),
                    }
                    sh_ctex = sh.get('sheenColorTexture', None) if isinstance(sh, dict) else getattr(sh, 'sheenColorTexture', None)
                    if sh_ctex is not None:
                        tex_idx = sh_ctex.get('index', None) if isinstance(sh_ctex, dict) else getattr(sh_ctex, 'index', None)
                        if tex_idx is not None:
                            gmat.extensions['sheen']['color_texture'] = _load_texture_image(gltf, tex_idx)

                if 'KHR_materials_transmission' in ext:
                    tr = ext['KHR_materials_transmission']
                    gmat.extensions['transmission'] = {
                        'factor': tr.get('transmissionFactor', 0.0) if isinstance(tr, dict) else getattr(tr, 'transmissionFactor', 0.0),
                    }
                    tr_tex = tr.get('transmissionTexture', None) if isinstance(tr, dict) else getattr(tr, 'transmissionTexture', None)
                    if tr_tex is not None:
                        tex_idx = tr_tex.get('index', None) if isinstance(tr_tex, dict) else getattr(tr_tex, 'index', None)
                        if tex_idx is not None:
                            gmat.extensions['transmission']['texture'] = _load_texture_image(gltf, tex_idx)

                if 'KHR_materials_ior' in ext:
                    ior_ext = ext['KHR_materials_ior']
                    gmat.extensions['ior'] = {
                        'ior': ior_ext.get('ior', 1.5) if isinstance(ior_ext, dict) else getattr(ior_ext, 'ior', 1.5),
                    }

                if 'KHR_materials_emissive_strength' in ext:
                    es = ext['KHR_materials_emissive_strength']
                    if 'emissive_strength' not in gmat.extensions:  # core 2.1 form wins
                        gmat.extensions['emissive_strength'] = {
                            'emissiveStrength': es.get('emissiveStrength', 1.0) if isinstance(es, dict) else getattr(es, 'emissiveStrength', 1.0),
                        }

                if 'KHR_materials_unlit' in ext:
                    gmat.extensions['unlit'] = {}
            scene.materials.append(gmat)
    else:
        scene.materials.append(GltfMaterial(name="default"))

    # --- Load meshes ---
    if gltf.meshes:
        raw_meshes = raw.get("meshes") or []
        for mi, mesh in enumerate(gltf.meshes):
            ids = []
            raw_prims = (raw_meshes[mi].get("primitives") or []) if mi < len(raw_meshes) else []
            for pi, prim in enumerate(mesh.primitives):
                gmesh = _load_primitive(gltf, prim, raw_prims[pi] if pi < len(raw_prims) else {},
                                        mesh.name or "unnamed")
                ids.append(len(scene.meshes))
                scene.meshes.append(gmesh)
            scene.mesh_primitives.append(ids)

    # --- Load nodes ---
    if gltf.nodes:
        raw_nodes = raw.get("nodes") or []
        for i, node in enumerate(gltf.nodes):
            transform = _node_transform(node)
            gnode = GltfNode(
                name=node.name or f"node_{i}",
                transform=transform,
                world_transform=np.eye(4, dtype=np.float32),
                mesh_index=node.mesh if node.mesh is not None else -1,
                camera_index=node.camera if node.camera is not None else -1,
                children=list(node.children) if node.children else [],
                visible=_node_visible(raw_nodes[i] if i < len(raw_nodes) else {}, gated),
                bounding_volume=_parse_bounding_volume(raw_nodes[i] if i < len(raw_nodes) else {}),
                external_asset=(raw_nodes[i].get("externalAsset", -1)
                                if i < len(raw_nodes) and isinstance(raw_nodes[i].get("externalAsset"), int)
                                else -1),
            )
            # Check for light extension on node
            if hasattr(node, 'extensions') and node.extensions:
                light_ext = node.extensions.get("KHR_lights_punctual", {}) if isinstance(node.extensions, dict) else {}
                if not isinstance(light_ext, dict) and hasattr(light_ext, '__dict__'):
                    light_ext = vars(light_ext)
                if "light" in light_ext:
                    gnode.light_index = light_ext["light"]
            scene.nodes.append(gnode)

        # Set parent indices
        for i, node in enumerate(scene.nodes):
            for child_idx in node.children:
                if 0 <= child_idx < len(scene.nodes):
                    scene.nodes[child_idx].parent = i

    # --- Root nodes ---
    if gltf.scenes and gltf.scene is not None:
        gltf_scene = gltf.scenes[gltf.scene]
        scene.root_nodes = list(gltf_scene.nodes) if gltf_scene.nodes else []
    elif nested:
        # External asset without a default scene attaches nothing (spec: Referencing External Assets).
        scene.root_nodes = []
    elif scene.nodes:
        # Find orphan nodes (no parent)
        scene.root_nodes = [
            i for i, n in enumerate(scene.nodes) if n.parent == -1
        ]

    scene.visibility_animations = _parse_visibility_animations(gltf, raw, gated)

    # --- Load cameras ---
    if gltf.cameras:
        for cam in gltf.cameras:
            gcam = GltfCamera(name=cam.name or "camera")
            if cam.type == "perspective" and cam.perspective:
                gcam.fov_y = cam.perspective.yfov or math.radians(60)
                gcam.aspect = cam.perspective.aspectRatio or 1.0
                gcam.near = cam.perspective.znear or 0.01
                gcam.far = cam.perspective.zfar or 1000.0
            scene.cameras.append(gcam)

    # --- Load lights (KHR_lights_punctual) ---
    if hasattr(gltf, 'extensions') and gltf.extensions:
        lights_ext = gltf.extensions.get("KHR_lights_punctual", {}) if isinstance(gltf.extensions, dict) else {}
        lights_list = lights_ext.get("lights", [])
        for light_data in lights_list:
            glight = GltfLight(
                name=light_data.get("name", "light"),
                type=light_data.get("type", "directional"),
                color=tuple(light_data.get("color", [1, 1, 1])),
                intensity=light_data.get("intensity", 1.0),
                range=light_data.get("range", 0.0),
            )
            if glight.type == "spot":
                spot = light_data.get("spot", {})
                glight.inner_cone_angle = spot.get("innerConeAngle", 0.0)
                glight.outer_cone_angle = spot.get("outerConeAngle", math.pi / 4)
            scene.lights.append(glight)

    scene.shapes = _parse_shapes(raw)
    if not nested:
        scene.unique_ids = _resolve_unique_ids(raw, scene)
    _instantiate_external_assets(raw, scene, resolver, ctx)
    del scene._parent_buffers

    # Lights attached only to effectively-invisible nodes are not rendered
    # (spec Visibility). Computed once at load; animated `visible` is parse-only here.
    referenced: dict = {}
    for i, n in enumerate(scene.nodes):
        if 0 <= n.light_index < len(scene.lights):
            eff, j, seen = True, i, set()
            while j >= 0 and j not in seen:
                seen.add(j)
                eff = eff and scene.nodes[j].visible
                j = scene.nodes[j].parent
            referenced[n.light_index] = referenced.get(n.light_index, False) or eff
    for li, any_visible in referenced.items():
        scene.lights[li].visible = any_visible

    return scene


# ===========================================================================
# Helpers
# ===========================================================================

def _node_transform(node) -> np.ndarray:
    """Compute 4x4 transform matrix from a glTF node's TRS or matrix."""
    if node.matrix:
        return np.array(node.matrix, dtype=np.float32).reshape(4, 4)

    t = np.eye(4, dtype=np.float32)
    if node.translation:
        t[3, 0] = node.translation[0]
        t[3, 1] = node.translation[1]
        t[3, 2] = node.translation[2]

    r = np.eye(4, dtype=np.float32)
    if node.rotation:
        r = _quat_to_mat4(node.rotation)

    s = np.eye(4, dtype=np.float32)
    if node.scale:
        s[0, 0] = node.scale[0]
        s[1, 1] = node.scale[1]
        s[2, 2] = node.scale[2]

    # Row-vector convention: v' = v @ S @ R @ T (scale, then rotate, then translate)
    return s @ r @ t


def _quat_to_mat4(q) -> np.ndarray:
    """Convert quaternion [x, y, z, w] to 4x4 rotation matrix."""
    x, y, z, w = q
    m = np.eye(4, dtype=np.float32)
    m[0, 0] = 1 - 2 * (y*y + z*z)
    m[0, 1] = 2 * (x*y + z*w)
    m[0, 2] = 2 * (x*z - y*w)
    m[1, 0] = 2 * (x*y - z*w)
    m[1, 1] = 1 - 2 * (x*x + z*z)
    m[1, 2] = 2 * (y*z + x*w)
    m[2, 0] = 2 * (x*z + y*w)
    m[2, 1] = 2 * (y*z - x*w)
    m[2, 2] = 1 - 2 * (x*x + y*y)
    return m


_PLACEHOLDER_RGBA = np.tile(np.array([255, 0, 255, 255], dtype=np.uint8), (4, 4, 1))


def _load_texture_image(gltf, texture_index: int) -> Optional[np.ndarray]:
    """Load a texture image from glTF as RGBA uint8 numpy array.

    Handles PNG/JPEG and, via Pillow, WebP (both with EXT_texture_webp and, for
    minVersion >= 2.1, as a plain `texture.source`). If the image cannot be
    decoded (e.g. Pillow built without WebP) a warning is emitted and a 4x4
    magenta placeholder is returned.
    """
    try:
        from PIL import Image as PILImage
        import io
    except ImportError:
        return None

    if texture_index is None or texture_index < 0:
        return None
    if texture_index >= len(gltf.textures):
        return None

    tex = gltf.textures[texture_index]
    source = tex.source
    # EXT_texture_webp: extension source preferred when present
    raw_tex = ((getattr(gltf, "_lux_raw", {}) or {}).get("textures") or [])
    if texture_index < len(raw_tex):
        webp = (raw_tex[texture_index].get("extensions") or {}).get("EXT_texture_webp")
        if isinstance(webp, dict) and isinstance(webp.get("source"), int):
            source = webp["source"]
    if source is None or source < 0:
        return None
    if source >= len(gltf.images):
        return None

    img_info = gltf.images[source]
    img_bytes = None
    if img_info.bufferView is not None:
        bv = gltf.bufferViews[img_info.bufferView]
        data = _buffer_bytes(gltf, bv.buffer)
        if data is None:
            return None
        offset = bv.byteOffset or 0
        img_bytes = bytes(data[offset:offset + bv.byteLength])
    elif img_info.uri and img_info.uri.startswith("data:"):
        img_bytes = _decode_data_uri(img_info.uri)
    elif img_info.uri:
        res = (getattr(gltf, "_lux_resolver", None) or _Resolver(Path("."))).read(img_info.uri)
        if res is None:
            warnings.warn(f"external image not found: {img_info.uri}")
        else:
            img_bytes = res[0]
    if img_bytes is None:
        return None

    try:
        img = PILImage.open(io.BytesIO(img_bytes))
        img = img.convert("RGBA")
        return np.array(img, dtype=np.uint8)
    except Exception as exc:
        is_webp = img_bytes[:4] == b"RIFF" and img_bytes[8:12] == b"WEBP"
        if is_webp:
            warnings.warn(
                f"WebP image {source} could not be decoded ({exc}); Pillow needs WebP "
                "support. Using a magenta placeholder.")
            return _PLACEHOLDER_RGBA.copy()
        return None


def _load_primitive(gltf, prim, raw_prim: dict, mesh_name: str) -> GltfMesh:
    """Load a single mesh primitive, producing interleaved vertex data.

    Quantized (int8/uint8/int16/uint16, normalized or not) POSITION / NORMAL /
    TANGENT / TEXCOORD_n are converted to float32. TEXCOORD_n gaps are legal:
    vertex_data carries set 0 (zeros when absent) and all present sets are kept in
    `texcoord_sets`.
    """
    attrs = _prim_attributes(raw_prim)
    if attrs.get("POSITION") is None:
        return GltfMesh(mesh_name, b"", b"", 0, 0)

    pos = _read_accessor_array(gltf, attrs["POSITION"])[:, :3]
    n = len(pos)
    normals = _read_accessor_array(gltf, attrs["NORMAL"])[:, :3] if attrs.get("NORMAL") is not None else None
    tangents = _read_accessor_array(gltf, attrs["TANGENT"])[:, :4] if attrs.get("TANGENT") is not None else None

    texcoord_sets = {}
    for name, idx in attrs.items():
        if name.startswith("TEXCOORD_") and name[9:].isdigit() and idx is not None:
            texcoord_sets[int(name[9:])] = _read_accessor_array(gltf, idx)[:, :2]

    has_tangents = tangents is not None
    cols = 12 if has_tangents else 8
    vertex_stride = 48 if has_tangents else 32

    vb = np.zeros((n, cols), dtype=np.float32)
    vb[:, 0:3] = pos
    vb[:, 3:6] = normals if normals is not None else np.array([0, 1, 0], dtype=np.float32)
    if 0 in texcoord_sets:
        vb[:, 6:8] = texcoord_sets[0]
    if has_tangents:
        vb[:, 8:12] = tangents
    vertex_data = vb.tobytes()

    # Load indices
    if prim.indices is not None:
        indices = _read_accessor_int(gltf, prim.indices)
        index_data = struct.pack(f"{len(indices)}I", *indices)
        num_indices = len(indices)
    else:
        index_data = np.arange(n, dtype=np.uint32).tobytes()
        num_indices = n

    material_index = prim.material if prim.material is not None else 0

    return GltfMesh(
        name=mesh_name,
        vertex_data=vertex_data,
        index_data=index_data,
        num_vertices=n,
        num_indices=num_indices,
        material_index=material_index,
        has_tangents=has_tangents,
        vertex_stride=vertex_stride,
        texcoord_sets=texcoord_sets,
    )


def mesh_vertex_data_for_material(mesh: GltfMesh, material: Optional[GltfMaterial]) -> bytes:
    """Vertex data whose UV slot holds the set the material samples.

    The interleaved layout has a single UV slot (set 0). When every textured slot of
    the material uses the same non-zero set N and the primitive has TEXCOORD_N, that
    set is swapped into the UV slot so `texCoord: 1` materials still sample set 1
    even when TEXCOORD_0 is absent. Otherwise vertex_data is returned unchanged.
    """
    if material is None or not mesh.texcoord_sets or not material.tex_coords:
        return mesh.vertex_data
    sets = set(material.tex_coords.values())
    if len(sets) != 1:
        return mesh.vertex_data
    want = next(iter(sets))
    if want == 0 or want not in mesh.texcoord_sets:
        return mesh.vertex_data
    arr = np.frombuffer(mesh.vertex_data, dtype=np.float32).reshape(
        mesh.num_vertices, mesh.vertex_stride // 4).copy()
    arr[:, 6:8] = mesh.texcoord_sets[want]
    return arr.tobytes()


_COMPONENT_DTYPES = {
    5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16,
    5124: np.int32, 5125: np.uint32, 5126: np.float32,
    # glTF 2.1 / KHR_accessor_float16 / KHR_accessor_float64 draft component types
    5130: np.float64, 5131: np.float16, 5134: np.int64, 5135: np.uint64,
}


def decode_accessor(data: bytes, component_type: int, type_name: str, count: int,
                    byte_offset: int = 0, byte_stride: Optional[int] = None,
                    normalized: bool = False) -> np.ndarray:
    """Decode `count` accessor elements from `data` into float32 (count, components).

    Handles every glTF component type including the 2.1 additions: int32 (5124),
    float64 (5130), float16 (5131) and int64/uint64 (5134/5135, converted to float with a
    warning: values beyond 2**24 lose precision). Normalized integers use the glTF
    formulas (signed: max(c/max, -1), unsigned: c/max); normalized is ignored for
    float/int32/int64 types (the spec forbids it).
    """
    ncomp = _component_count(type_name)
    dtype = np.dtype(_COMPONENT_DTYPES.get(component_type, np.float32)).newbyteorder("<")
    if component_type in (5134, 5135):
        warnings.warn("64-bit integer accessor (componentType %d) converted to float32; precision may be lost"
                      % component_type)
    elem_bytes = dtype.itemsize * ncomp
    stride = byte_stride or elem_bytes
    if stride == elem_bytes:
        arr = np.frombuffer(data, dtype=dtype, count=count * ncomp, offset=byte_offset).reshape(count, ncomp)
    else:
        arr = np.empty((count, ncomp), dtype=dtype)
        for i in range(count):
            arr[i] = np.frombuffer(data, dtype=dtype, count=ncomp, offset=byte_offset + i * stride)
    arr = arr.astype(np.float64)
    if normalized and dtype.kind in "iu" and component_type in (5120, 5121, 5122, 5123):
        if dtype.kind == "i":
            arr = np.maximum(arr / float(np.iinfo(dtype).max), -1.0)
        else:
            arr = arr / float(np.iinfo(dtype).max)
    return arr.astype(np.float32)


def _read_accessor_array(gltf, accessor_index: int) -> np.ndarray:
    """Read an accessor as float32 (count, components). See `decode_accessor`.
    Sparse accessors and missing bufferViews yield zeros (sparse overrides are not applied)."""
    acc = gltf.accessors[accessor_index]
    ncomp = _component_count(acc.type)
    if acc.bufferView is None:
        return np.zeros((acc.count, ncomp), dtype=np.float32)
    bv = gltf.bufferViews[acc.bufferView]
    data = _buffer_bytes(gltf, bv.buffer)
    if data is None:
        return np.zeros((acc.count, ncomp), dtype=np.float32)
    return decode_accessor(data, acc.componentType, acc.type, acc.count,
                           (bv.byteOffset or 0) + (acc.byteOffset or 0),
                           getattr(bv, "byteStride", None), bool(acc.normalized))


def read_accessor_dict(gltf: dict, bin_data: bytes, index: int) -> np.ndarray:
    """Dict-JSON flavour of `_read_accessor_array` for readers that hold raw glTF JSON +
    one binary blob (splat / harness readers). Supports all component types; a missing
    bufferView yields zeros."""
    a = gltf["accessors"][index]
    if "bufferView" not in a:
        return np.zeros((a["count"], _component_count(a["type"])), dtype=np.float32)
    bv = gltf["bufferViews"][a["bufferView"]]
    return decode_accessor(bin_data, a["componentType"], a["type"], a["count"],
                           bv.get("byteOffset", 0) + a.get("byteOffset", 0),
                           bv.get("byteStride"), bool(a.get("normalized", False)))


def _read_accessor_int(gltf, accessor_index: int) -> list[int]:
    """Read an integer accessor (indices) from the glTF binary data."""
    acc = gltf.accessors[accessor_index]
    if acc.bufferView is None:
        return [0] * acc.count
    bv = gltf.bufferViews[acc.bufferView]
    data = _buffer_bytes(gltf, bv.buffer)
    if data is None:
        return []
    dtype = np.dtype(_COMPONENT_DTYPES.get(acc.componentType, np.uint32)).newbyteorder("<")
    offset = (bv.byteOffset or 0) + (acc.byteOffset or 0)
    stride = getattr(bv, "byteStride", None) or dtype.itemsize
    if stride == dtype.itemsize:
        return np.frombuffer(data, dtype=dtype, count=acc.count, offset=offset).astype(np.uint32).tolist()
    return [int(np.frombuffer(data, dtype=dtype, count=1, offset=offset + i * stride)[0])
            for i in range(acc.count)]


def _component_count(accessor_type: str) -> int:
    """Number of components for a glTF accessor type."""
    return {
        "SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4,
        "MAT2": 4, "MAT3": 9, "MAT4": 16,
    }.get(accessor_type, 1)


def _prim_attributes(raw_prim: dict) -> dict:
    """Attribute name -> accessor index from the raw JSON (pygltflib only models a
    fixed attribute set and would drop TEXCOORD_2+)."""
    return {k: v for k, v in (raw_prim.get("attributes") or {}).items() if isinstance(v, int)}


# ===========================================================================
# Containers, versions, buffers
# ===========================================================================

class GltfLoadError(ValueError):
    """Raised when a glTF/GLB cannot or must not be loaded."""


_CHUNK_JSON = 0x4E4F534A
_CHUNK_BIN = 0x004E4942


def parse_version(v) -> Optional[tuple]:
    """Parse "major.minor" into (int, int); None if malformed."""
    if not isinstance(v, str):
        return None
    parts = v.strip().split(".")
    if len(parts) != 2 or not all(p.isdigit() for p in parts):
        return None
    return int(parts[0]), int(parts[1])


def version_at_least(v, minimum: tuple) -> bool:
    """True when version string `v` >= `minimum` (numeric: "2.10" > "2.1")."""
    pv = parse_version(v)
    return pv is not None and pv >= tuple(minimum)


def parse_glb(data: bytes):
    """Parse GLBv2/GLBv3. Returns (main_json_dict, chunks, glb_version).

    chunks: list of (chunk_type, chunk_encoding, payload_bytes_or_None); payload is
    None for chunks with an unknown encoding (refused when used). Raises
    GltfLoadError for malformed files or a main JSON chunk with unknown encoding.
    """
    if len(data) < 12 or data[:4] != b"glTF":
        raise GltfLoadError("not a GLB file (bad magic)")
    version = struct.unpack_from("<I", data, 4)[0]
    chunks = []
    if version == 2:
        total = struct.unpack_from("<I", data, 8)[0]
        pos = 12
        total = min(total, len(data)) if total else len(data)
        while pos + 8 <= total:
            clen, ctype = struct.unpack_from("<II", data, pos)
            pos += 8
            if pos + clen > len(data):
                raise GltfLoadError("GLBv2 chunk exceeds file length")
            chunks.append((ctype, 0, data[pos:pos + clen]))
            pos += clen
    elif version == 3:
        if len(data) < 16:
            raise GltfLoadError("truncated GLBv3 header")
        total = struct.unpack_from("<Q", data, 8)[0]
        if total >> 63:
            raise GltfLoadError("GLBv3 total length has MSB set")
        total = min(total, len(data))
        pos = 16
        while pos + 16 <= total:
            ctype, enc, clen = struct.unpack_from("<IIQ", data, pos)
            if clen >> 63:
                raise GltfLoadError("GLBv3 chunkLength has MSB set")
            pos += 16
            if pos + clen > len(data):
                raise GltfLoadError("GLBv3 chunk exceeds file length")
            chunks.append((ctype, enc, data[pos:pos + clen] if enc == 0 else None))
            pos += clen
            pos = (pos + 7) & ~7  # next chunk starts 8-byte aligned; padding not in length
    else:
        raise GltfLoadError(f"unsupported GLB container version {version}")

    for i, (ctype, enc, payload) in enumerate(chunks):
        if ctype == _CHUNK_JSON:
            if payload is None:
                raise GltfLoadError(
                    f"main glTF JSON chunk has unknown chunk encoding 0x{enc:08X}; refusing file")
            if version == 2 and i != 0:
                raise GltfLoadError("GLBv2: JSON chunk must be first")
            try:
                return json.loads(payload.decode("utf-8").rstrip("\x00 \t\r\n")), chunks, version
            except ValueError as exc:
                raise GltfLoadError(f"invalid glTF JSON chunk: {exc}")
    raise GltfLoadError("GLB has no JSON chunk")


def _decode_data_uri(uri: str) -> Optional[bytes]:
    head, _, payload = uri.partition(",")
    if ";base64" in head:
        return base64.b64decode(payload)
    return None


def resolve_buffers(raw: dict, chunks, glb_version: int, base_dir: Path, resolver=None) -> list:
    """Return one bytes object (or None if unresolvable) per glTF buffer.

    Resolution order per buffer: `chunk` (GLB chunk index, any type), `uri`
    (data: or relative file), else buffer 0 implicitly uses the BIN chunk at chunk
    index 1 (GLBv3 requires it to exist; GLBv2 keeps its lenient behaviour).
    Referencing a chunk with unknown encoding raises GltfLoadError.
    """
    out = []
    for i, b in enumerate(raw.get("buffers") or []):
        data = None
        if "chunk" in b and b["chunk"] is not None:
            if chunks is None:
                raise GltfLoadError(f"buffer {i} references chunk {b['chunk']} but file is not a GLB")
            ci = b["chunk"]
            if not isinstance(ci, int) or not (0 <= ci < len(chunks)):
                raise GltfLoadError(f"buffer {i} references missing chunk {ci}")
            _, enc, payload = chunks[ci]
            if payload is None:
                raise GltfLoadError(
                    f"buffer {i} references chunk {ci} with unknown chunk encoding 0x{enc:08X}; refusing")
            data = payload
        elif b.get("uri") is not None:
            uri = b["uri"]
            res = (resolver or _Resolver(base_dir)).read(uri)
            data = res[0] if res else None
            if data is None and not uri.startswith("data:"):
                warnings.warn(f"external buffer not found: {Path(base_dir) / uri}")
        elif i == 0 and chunks is not None:
            if glb_version == 3:
                if len(chunks) < 2 or chunks[1][0] != _CHUNK_BIN:
                    raise GltfLoadError("buffer 0 has no chunk/uri but chunk 1 is not a BIN chunk")
                if chunks[1][2] is None:
                    raise GltfLoadError("implicit BIN chunk has unknown chunk encoding; refusing")
                data = chunks[1][2]
            else:
                for ctype, _, payload in chunks[1:]:
                    if ctype == _CHUNK_BIN:
                        data = payload
                        break
        out.append(data)
    return out


def read_glb_json_and_buffer0(path) -> tuple:
    """Read a GLBv2/GLBv3 file; return (main_json_dict, buffer0_bytes_or_b"").

    Shared by the harness/splat readers that only need buffer 0.
    """
    path = Path(path)
    raw, chunks, version = parse_glb(path.read_bytes())
    bufs = resolve_buffers(raw, chunks, version, path.parent) if raw.get("buffers") else []
    return raw, (bufs[0] if bufs and bufs[0] is not None else b"")


def _buffer_bytes(gltf, buffer_index: int) -> Optional[bytes]:
    bufs = getattr(gltf, "_lux_buffers", None) or []
    if buffer_index is None or not (0 <= buffer_index < len(bufs)):
        return None
    return bufs[buffer_index]


# ===========================================================================
# glTF 2.1: unique IDs, shapes, bounding volumes, external assets
# ===========================================================================

# Forbidden unique ID characters (spec "Unique IDs") plus control characters.
_UID_FORBIDDEN = set('"#*,.:|?@<>{}[]/\\%')


def resolve_json_pointer(root, pointer: str):
    """RFC 6901 pointer lookup. Returns (found, value)."""
    if pointer == "":
        return True, root
    if not pointer.startswith("/"):
        return False, None
    cur = root
    for part in pointer[1:].split("/"):
        import re
        if re.search(r"~(?![01])", part):
            return False, None
        key = part.replace("~1", "/").replace("~0", "~")
        if isinstance(cur, list):
            if not re.fullmatch(r"0|[1-9][0-9]*", key) or int(key) >= len(cur):
                return False, None
            cur = cur[int(key)]
        elif isinstance(cur, dict) and key in cur:
            cur = cur[key]
        else:
            return False, None
    return True, cur


def _validate_21_structure(raw: dict) -> None:
    """Hard errors for document-level 2.1 constructs (uniqueIds, files, external assets,
    bounding volumes). Raises GltfLoadError with a message naming the problem."""
    uids = raw.get("uniqueIds")
    if uids is not None:
        if not isinstance(uids, dict):
            raise GltfLoadError("uniqueIds must be an object")
        for uid, entry in uids.items():
            if uid == "":
                raise GltfLoadError("unique ID must not be an empty string")
            bad = next((c for c in uid if c in _UID_FORBIDDEN or ord(c) < 0x20 or 0x7F <= ord(c) <= 0x9F), None)
            if bad is not None:
                raise GltfLoadError(f"unique ID {uid!r} contains a forbidden character {bad!r}")
            ptr = entry.get("pointer") if isinstance(entry, dict) else None
            if not isinstance(ptr, str) or ptr == "":
                raise GltfLoadError(f"unique ID {uid!r}: pointer must be a non-empty string")
            if ptr == "/uniqueIds" or ptr.startswith("/uniqueIds/"):
                raise GltfLoadError(f"unique ID {uid!r}: pointer must not point into uniqueIds")
            if not resolve_json_pointer(raw, ptr)[0]:
                raise GltfLoadError(f"unique ID {uid!r}: pointer {ptr!r} does not resolve to an element of the asset")
    files = raw.get("files") or []
    for i, f in enumerate(files):
        if not isinstance(f, dict) or not isinstance(f.get("mimeType"), str):
            raise GltfLoadError(f"files[{i}] requires a mimeType")
        if ("uri" in f) == ("bufferView" in f):
            raise GltfLoadError(f"files[{i}] must define exactly one of uri or bufferView")
        for a in f.get("aliases") or []:
            if not (isinstance(a, dict) and isinstance(a.get("alias"), str)
                    and isinstance(a.get("file"), int) and 0 <= a["file"] < len(files)):
                raise GltfLoadError(f"files[{i}].aliases entries need a string alias and a valid file index")
    eas = raw.get("externalAssets") or []
    for i, ea in enumerate(eas):
        fi = ea.get("file") if isinstance(ea, dict) else None
        if not (isinstance(fi, int) and 0 <= fi < len(files)):
            raise GltfLoadError(f"externalAssets[{i}].file does not reference an existing file")
        if files[fi].get("mimeType") not in ("model/gltf+json", "model/gltf-binary"):
            raise GltfLoadError(
                f"externalAssets[{i}] file must have mimeType model/gltf+json or model/gltf-binary")
    shapes = raw.get("shapes") or []
    for i, n in enumerate(raw.get("nodes") or []):
        if not isinstance(n, dict):
            continue
        if "externalAsset" in n:
            ea = n["externalAsset"]
            if not (isinstance(ea, int) and 0 <= ea < len(eas)):
                raise GltfLoadError(f"nodes[{i}].externalAsset does not reference an existing externalAssets entry")
            if "mesh" in n:
                raise GltfLoadError(f"nodes[{i}]: a node must not define both externalAsset and mesh")
        bv = n.get("boundingVolume")
        if bv is not None:
            si = bv.get("shape") if isinstance(bv, dict) else None
            if not (isinstance(si, int) and 0 <= si < len(shapes)):
                raise GltfLoadError(f"nodes[{i}].boundingVolume.shape does not reference an existing shape")
            if shapes[si].get("type") not in ("box", "sphere"):
                raise GltfLoadError(f"nodes[{i}].boundingVolume: shapes must be box or sphere")


def _parse_bounding_volume(rnode: dict) -> Optional[GltfBoundingVolume]:
    bv = rnode.get("boundingVolume")
    if not isinstance(bv, dict) or not isinstance(bv.get("shape"), int):
        return None
    return GltfBoundingVolume(
        shape=bv["shape"],
        translation=tuple(bv.get("translation") or (0.0, 0.0, 0.0)),
        rotation=tuple(bv.get("rotation") or (0.0, 0.0, 0.0, 1.0)),
        scale=tuple(bv.get("scale") or (1.0, 1.0, 1.0)),
    )


_SHAPE_DEFAULTS = {
    "sphere": {"radius": 0.5},
    "box": {"size": [1.0, 1.0, 1.0]},
    "cylinder": {"height": 2.0, "radiusTop": 0.5, "radiusBottom": 0.5},
    "capsule": {"height": 1.0, "radiusTop": 0.5, "radiusBottom": 0.5},
    "plane": {},   # sizeX/sizeZ absent = infinite
}


def _parse_shapes(raw: dict) -> list:
    out = []
    for i, sh in enumerate(raw.get("shapes") or []):
        if not isinstance(sh, dict) or not isinstance(sh.get("type"), str):
            raise GltfLoadError(f"shapes[{i}].type is required")
        t = sh["type"]
        sub = sh.get(t) if isinstance(sh.get(t), dict) else {}
        if t in ("mesh", "convexMesh") and not isinstance(sh.get(t), dict):
            raise GltfLoadError(f"shapes[{i}]: a {t} shape requires a {t} sub-object")
        params = dict(_SHAPE_DEFAULTS.get(t, {}))
        params.update(sub)
        out.append(GltfShape(name=sh.get("name", f"shape_{i}"), type=t, params=params,
                             mesh=sub.get("mesh", -1) if t in ("mesh", "convexMesh") else -1))
    return out


def bounding_volume_matrix(bv: GltfBoundingVolume) -> np.ndarray:
    """Local 4x4 of a bounding volume's TRS (row-vector convention, like node.transform)."""
    class _N:  # reuse _node_transform
        matrix = None
        translation = list(bv.translation)
        rotation = list(bv.rotation)
        scale = list(bv.scale)
    return _node_transform(_N)


def bounding_volume_world_aabb(scene: GltfScene, node_index: int):
    """Conservative world-space AABB (min, max) of a node's bounding volume, or None.

    The shape is transformed by bvTRS * nodeWorld; the result encloses the transformed shape even for
    non-uniform scale / skew (box: all 8 corners; sphere: exact ellipsoid extents). Requires
    `flatten_scene` to have computed `world_transform`.
    """
    node = scene.nodes[node_index]
    bv = node.bounding_volume
    if bv is None or not (0 <= bv.shape < len(scene.shapes)):
        return None
    shape = scene.shapes[bv.shape]
    m = (bounding_volume_matrix(bv) @ node.world_transform).astype(np.float64)
    if shape.type == "box":
        half = np.array(shape.params["size"], dtype=np.float64) * 0.5
        corners = np.array([[sx * half[0], sy * half[1], sz * half[2], 1.0]
                            for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
        pts = (corners @ m)[:, :3]
        return pts.min(axis=0), pts.max(axis=0)
    if shape.type == "sphere":
        r = float(shape.params["radius"])
        c = m[3, :3]
        ext = r * np.sqrt((m[:3, :3] ** 2).sum(axis=0))
        return c - ext, c + ext
    return None


def _resolve_unique_ids(raw: dict, scene: GltfScene) -> dict:
    out = {}
    for uid, entry in (raw.get("uniqueIds") or {}).items():
        ptr = entry["pointer"]
        parts = ptr.strip("/").split("/")
        obj = None
        if len(parts) == 2 and parts[1].isdigit():
            idx = int(parts[1])
            table = {
                "nodes": scene.nodes,
                "meshes": [[scene.meshes[i] for i in ids] for ids in scene.mesh_primitives],
                "materials": scene.materials,
                "cameras": scene.cameras,
                "shapes": scene.shapes,
            }.get(parts[0])
            if table is not None and idx < len(table):
                obj = table[idx]
        if obj is None:
            obj = resolve_json_pointer(raw, ptr)[1]
        out[uid] = GltfUniqueId(uid=uid, pointer=ptr, obj=obj)
    return out


def _file_entity(raw: dict, buffers: list, resolver: "_Resolver", file_index: int):
    """Load files[file_index] -> (bytes, base_dir, identity_key) or None."""
    f = raw["files"][file_index]
    if "bufferView" in f:
        views = raw.get("bufferViews") or []
        bvi = f["bufferView"]
        if not (isinstance(bvi, int) and 0 <= bvi < len(views)):
            raise GltfLoadError(f"files[{file_index}].bufferView does not reference an existing bufferView")
        bv = views[bvi]
        data = buffers[bv["buffer"]] if bv.get("buffer", 0) < len(buffers) else None
        if data is None:
            return None
        off = bv.get("byteOffset", 0)
        blob = bytes(data[off:off + bv["byteLength"]])
        import hashlib
        # Embedded files resolve relative URIs against the parent's base.
        return blob, resolver.base_dir, f"bufferView:{hashlib.sha1(blob).hexdigest()}"
    return resolver.read(f["uri"])


def _instantiate_external_assets(raw: dict, scene: GltfScene, resolver: "_Resolver", ctx: "_LoadCtx") -> None:
    """For every node with `externalAsset`, load the referenced glTF (once per file) and attach copies
    of its default scene's root nodes as children. Geometry/materials are merged once per nested
    asset and shared by all instances; nodes, lights and cameras are copied per instance."""
    import dataclasses
    host_nodes = [i for i, n in enumerate(scene.nodes) if n.external_asset >= 0]
    if not host_nodes:
        return
    files = raw.get("files") or []
    eas = raw.get("externalAssets") or []
    buffers = scene._parent_buffers
    merged: dict = {}      # nested-scene id -> (mesh_off, gmesh_off, mat_off)
    loaded: dict = {}      # externalAssets index -> nested GltfScene or None

    def load_nested(ea_index: int):
        if ea_index in loaded:
            return loaded[ea_index]
        fi = eas[ea_index]["file"]
        entity = _file_entity(raw, buffers, resolver, fi)
        if entity is None:
            warnings.warn(f"external asset file {files[fi].get('uri', files[fi].get('bufferView'))!r} "
                          "could not be read; nothing attached")
            loaded[ea_index] = None
            return None
        data, base, key = entity
        aliases = {}
        for a in files[fi].get("aliases") or []:
            aliases[a["alias"]] = (lambda idx=a["file"]: _file_entity(raw, buffers, resolver, idx))
        child_resolver = _Resolver(base, aliases)
        cache_key = key if not aliases else None
        if cache_key is not None and cache_key in ctx.cache:
            child = ctx.cache[cache_key]
        else:
            child = _load_asset_bytes(data, child_resolver, ctx, key=key, nested=True)
            if cache_key is not None:
                ctx.cache[cache_key] = child
        loaded[ea_index] = child
        return child

    for host in host_nodes:
        child = load_nested(scene.nodes[host].external_asset)
        scene.external_asset_instances += 1
        if child is None:
            continue
        scene.external_asset_instances += child.external_asset_instances
        if id(child) not in merged:
            mat_off = len(scene.materials)
            mesh_off = len(scene.meshes)
            gmesh_off = len(scene.mesh_primitives)
            scene.materials.extend(child.materials)
            for m in child.meshes:
                scene.meshes.append(dataclasses.replace(m, material_index=m.material_index + mat_off))
            for ids in child.mesh_primitives:
                scene.mesh_primitives.append([i + mesh_off for i in ids])
            merged[id(child)] = (mesh_off, gmesh_off, mat_off)
        _, gmesh_off, _ = merged[id(child)]

        # Copy the subtrees reachable from the nested default scene roots.
        remap: dict = {}
        order: list = []
        stack = list(reversed(child.root_nodes))
        while stack:
            old = stack.pop()
            if old in remap or not (0 <= old < len(child.nodes)):
                continue
            remap[old] = len(scene.nodes) + len(order)
            order.append(old)
            stack.extend(reversed(child.nodes[old].children))
        for old in order:
            src = child.nodes[old]
            new = dataclasses.replace(
                src,
                transform=src.transform.copy(),
                world_transform=np.eye(4, dtype=np.float32),
                mesh_index=(src.mesh_index + gmesh_off) if src.mesh_index >= 0 else -1,
                children=[remap[c] for c in src.children if c in remap],
                parent=-1,
                bounding_volume=(dataclasses.replace(src.bounding_volume)
                                 if src.bounding_volume is not None else None),
            )
            if 0 <= src.light_index < len(child.lights):
                scene.lights.append(dataclasses.replace(child.lights[src.light_index], visible=True))
                new.light_index = len(scene.lights) - 1
            if 0 <= src.camera_index < len(child.cameras):
                scene.cameras.append(dataclasses.replace(child.cameras[src.camera_index]))
                new.camera_index = len(scene.cameras) - 1
            scene.nodes.append(new)
        for old in order:
            for c in scene.nodes[remap[old]].children:
                scene.nodes[c].parent = remap[old]
        for r in child.root_nodes:
            if r in remap:
                scene.nodes[host].children.append(remap[r])
                scene.nodes[remap[r]].parent = host


# ===========================================================================
# 2.1 properties: visibility, texCoord sets, animation
# ===========================================================================

_TEXINFO_SLOTS = {
    "base_color": ("pbrMetallicRoughness", "baseColorTexture"),
    "metallic_roughness": ("pbrMetallicRoughness", "metallicRoughnessTexture"),
    "normal": (None, "normalTexture"),
    "occlusion": (None, "occlusionTexture"),
    "emissive": (None, "emissiveTexture"),
}


def _material_tex_coords(rmat: dict) -> dict:
    """{slot: texCoord set} for textures the material references (default set 0)."""
    out = {}
    for slot, (parent, key) in _TEXINFO_SLOTS.items():
        holder = rmat.get(parent) if parent else rmat
        info = (holder or {}).get(key) if isinstance(holder, dict) else None
        if isinstance(info, dict):
            tc = info.get("texCoord", 0)
            out[slot] = tc if isinstance(tc, int) else 0
    return out


def _node_visible(rnode: dict, gated: bool) -> bool:
    """Own visibility: core `visible` (only when minVersion >= 2.1) AND KHR_node_visibility."""
    vis = True
    if gated and isinstance(rnode.get("visible"), bool):
        vis = rnode["visible"]
    ext = (rnode.get("extensions") or {}).get("KHR_node_visibility")
    if isinstance(ext, dict) and isinstance(ext.get("visible"), bool):
        vis = vis and ext["visible"]
    return vis


def _parse_visibility_animations(gltf, raw: dict, gated: bool) -> list:
    """Parse animation channels targeting `visible` (core, gated) or
    KHR_animation_pointer `/nodes/N/(extensions/KHR_node_visibility/)visible`.
    STEP only; uint8 SCALAR output, nonzero = true. Not played back by the playground."""
    out = []
    for anim in raw.get("animations") or []:
        samplers = anim.get("samplers") or []
        for ch in anim.get("channels") or []:
            tgt = ch.get("target") or {}
            node = tgt.get("node")
            path = tgt.get("path")
            if path == "pointer":
                ptr = ((tgt.get("extensions") or {}).get("KHR_animation_pointer") or {}).get("pointer", "")
                parts = ptr.strip("/").split("/")
                if len(parts) >= 3 and parts[0] == "nodes" and parts[-1] == "visible" and parts[1].isdigit():
                    node = int(parts[1])
                else:
                    continue
            elif not (gated and path == "visible"):
                continue
            si = ch.get("sampler")
            if node is None or not isinstance(si, int) or si >= len(samplers):
                continue
            smp = samplers[si]
            if smp.get("interpolation", "LINEAR") != "STEP":
                warnings.warn("visible animation sampler must use STEP; channel ignored")
                continue
            times = _read_accessor_array(gltf, smp["input"]).reshape(-1)
            vals = _read_accessor_array(gltf, smp["output"]).reshape(-1) != 0
            out.append({"node": node, "times": times, "values": vals})
    return out
