// A module for the editor page's ?kinds= (the fixed JSON's kinds: box, ball): its default export is given the
// SceneView's registerKind and THREE. Here "ball" is a sphere; "box" stays the SceneView's box.
export default function kinds(registerKind, THREE) {
  registerKind('ball', () => ({ object: new THREE.Mesh(new THREE.SphereGeometry(0.5, 24, 16), new THREE.MeshStandardMaterial({ color: 0x5aa0e6 })) }));
}
