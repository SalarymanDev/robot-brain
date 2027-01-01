import { useEffect, useRef, useState } from "react";
import { StyleSheet, useWindowDimensions, View } from "react-native";
import {
  createFacePhysicsState,
  type FaceGeometry,
  neuromodulatorsToTarget,
  stepFacePhysics,
} from "./faceModel";
import type { FaceStateMessage } from "./types";

/**
 * 60 FPS native React Native parametric eye renderer driven by FacePhysicsState.
 */
export function FaceView({ state }: { state: FaceStateMessage }) {
  const { width, height } = useWindowDimensions();
  const stateRef = useRef(state);
  stateRef.current = state;

  const physRef = useRef(createFacePhysicsState(neuromodulatorsToTarget(state)));
  const [geom, setGeom] = useState<FaceGeometry>(() => neuromodulatorsToTarget(state));

  useEffect(() => {
    let rafId = 0;
    let lastMs = Date.now();
    const tick = () => {
      const now = Date.now();
      const dt = (now - lastMs) / 1000;
      lastMs = now;
      const next = stepFacePhysics(physRef.current, stateRef.current, dt);
      setGeom(next);
      rafId = requestAnimationFrame(tick);
    };
    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, []);

  const minDim = Math.min(width, height);
  const eyeW = minDim * 0.29 * geom.eyeScale;
  const eyeH = minDim * 0.34 * geom.eyeScale;
  const gap = minDim * 0.11;

  const dx = geom.gazeX * minDim * 0.09;
  const dy = geom.gazeY * minDim * 0.08;
  const color = `hsl(${geom.hueDeg.toFixed(0)}, 92%, ${(52 + 22 * geom.glow).toFixed(0)}%)`;

  const renderEye = (side: -1 | 1) => {
    const asym = side === -1 ? 1 + geom.squintAsymmetry : 1 - geom.squintAsymmetry;
    const h = Math.max(8, eyeH * asym * (1 - geom.blinkClosed * 0.94));
    const upperHeight = h * geom.upperLidDroop;
    const lowerHeight = h * 0.42 * geom.lowerLidCurve;
    const slantDeg = geom.upperLidSlant * 16 * side;

    return (
      <View
        key={side}
        style={[
          styles.eye,
          {
            width: eyeW,
            height: h,
            borderRadius: Math.min(eyeW, h) * 0.38,
            backgroundColor: color,
            transform: [{ translateX: dx }, { translateY: dy }],
          },
        ]}
      >
        {/* Specular highlight */}
        <View
          style={{
            position: "absolute",
            width: Math.min(eyeW, h) * 0.18 * geom.pupilScale,
            height: Math.min(eyeW, h) * 0.18 * geom.pupilScale,
            borderRadius: 999,
            backgroundColor: "rgba(255,255,255,0.32)",
            left: eyeW * 0.22 + geom.gazeX * eyeW * 0.12,
            top: h * 0.18 + geom.gazeY * h * 0.12,
          }}
        />
        {/* Upper eyelid */}
        {(upperHeight > 1 || Math.abs(slantDeg) > 1) && (
          <View
            style={{
              position: "absolute",
              top: -h * 0.25,
              left: -eyeW * 0.25,
              width: eyeW * 1.5,
              height: upperHeight + h * 0.25,
              backgroundColor: "#05070d",
              transform: [{ rotate: `${slantDeg}deg` }],
            }}
          />
        )}
        {/* Lower smiling crescent lid */}
        {lowerHeight > 2 && (
          <View
            style={{
              position: "absolute",
              bottom: -lowerHeight * 0.35,
              left: -eyeW * 0.15,
              width: eyeW * 1.3,
              height: lowerHeight * 1.35,
              borderTopLeftRadius: eyeW,
              borderTopRightRadius: eyeW,
              backgroundColor: "#05070d",
            }}
          />
        )}
      </View>
    );
  };

  return (
    <View style={styles.face} pointerEvents="none">
      {renderEye(-1)}
      <View style={{ width: gap }} />
      {renderEye(1)}
    </View>
  );
}

const styles = StyleSheet.create({
  face: {
    flex: 1,
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "center",
    backgroundColor: "#05070d",
  },
  eye: {
    overflow: "hidden",
  },
});
