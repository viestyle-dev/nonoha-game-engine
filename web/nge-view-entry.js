// The entry of the one-file bundle for pages that only look (../nonoha_game_engine/static/nge-view.bundle.js).
// It holds: the parts of three.js listed below (the rest is left out), the nonoha client (client-js, as NonohaClient),
// and the receiving, drawing and sound modules of the game engine. A page imports what it needs from this one file.
//
// To add a three.js class a page needs, add it to the list and run `npm run build` in the plugin's web/.
import {
  WebGLRenderer, Scene, Group, Object3D, Mesh, Points, Line, LineSegments, Sprite,
  PerspectiveCamera, HemisphereLight, DirectionalLight, AmbientLight, PointLight,
  Color, Vector2, Vector3, Quaternion, Euler, Matrix4, MathUtils, Clock,
  BufferGeometry, BufferAttribute, Float32BufferAttribute,
  BoxGeometry, PlaneGeometry, SphereGeometry, IcosahedronGeometry, TorusGeometry, TorusKnotGeometry,
  RingGeometry, CircleGeometry, CylinderGeometry, ConeGeometry,
  MeshBasicMaterial, MeshStandardMaterial, MeshLambertMaterial, PointsMaterial, LineBasicMaterial, SpriteMaterial,
  CanvasTexture, GridHelper, AxesHelper,
  AdditiveBlending, NormalBlending, DoubleSide, FrontSide, BackSide, SRGBColorSpace,
} from 'three';
import NonohaClient from 'nonoha-client';

export const THREE = Object.freeze({
  WebGLRenderer, Scene, Group, Object3D, Mesh, Points, Line, LineSegments, Sprite,
  PerspectiveCamera, HemisphereLight, DirectionalLight, AmbientLight, PointLight,
  Color, Vector2, Vector3, Quaternion, Euler, Matrix4, MathUtils, Clock,
  BufferGeometry, BufferAttribute, Float32BufferAttribute,
  BoxGeometry, PlaneGeometry, SphereGeometry, IcosahedronGeometry, TorusGeometry, TorusKnotGeometry,
  RingGeometry, CircleGeometry, CylinderGeometry, ConeGeometry,
  MeshBasicMaterial, MeshStandardMaterial, MeshLambertMaterial, PointsMaterial, LineBasicMaterial, SpriteMaterial,
  CanvasTexture, GridHelper, AxesHelper,
  AdditiveBlending, NormalBlending, DoubleSide, FrontSide, BackSide, SRGBColorSpace,
});
export { NonohaClient };
export { NgeClient, engineSource, SceneState, ClockSync } from '../nonoha_game_engine/static/nge-client.js';
export { SceneView, envelope, boxMaker, hueOf } from '../nonoha_game_engine/static/nge-three.js';
export { readSounds, SoundState, SoundPlayer, connectSounds, beepMaker, SOUND_FORMAT, SOUND_TEXT } from '../nonoha_game_engine/static/nge-audio.js';
