import AsyncStorage from "@react-native-async-storage/async-storage";
import { useKeepAwake } from "expo-keep-awake";
import * as ScreenOrientation from "expo-screen-orientation";
import { useEffect, useRef, useState } from "react";
import {
  Pressable,
  StyleSheet,
  Text,
  TextInput,
  View,
} from "react-native";
import { useSafeAreaInsets } from "react-native-safe-area-context";
import { RobotSenses, type EventSubscription } from "../modules/robot-senses";
import { BrainSocketClient } from "./brainSocket";
import { FaceView } from "./FaceView";
import { DEFAULT_FACE_STATE, type FaceStateMessage } from "./types";

const STORAGE_HOST_KEY = "robot_brain_host";

export function HeadApp() {
  useKeepAwake();
  const insets = useSafeAreaInsets();

  const [host, setHost] = useState("192.168.1.10:8000");
  const [connected, setConnected] = useState(false);
  const [sensesOn, setSensesOn] = useState(false);
  const [showOverlay, setShowOverlay] = useState(true);
  const [teachLabel, setTeachLabel] = useState("");
  const [faceState, setFaceState] = useState<FaceStateMessage>(DEFAULT_FACE_STATE);
  const [statusNote, setStatusNote] = useState("Enter Mac Brain IP and tap Connect");

  const socketRef = useRef<BrainSocketClient | null>(null);
  const subsRef = useRef<EventSubscription[]>([]);

  useEffect(() => {
    void ScreenOrientation.lockAsync(ScreenOrientation.OrientationLock.LANDSCAPE).catch(() => {});
    void AsyncStorage.getItem(STORAGE_HOST_KEY).then((saved) => {
      if (saved) setHost(saved);
    });
    const client = new BrainSocketClient({
      onFace: (msg) => setFaceState(msg),
      onStatus: (ok) => {
        setConnected(ok);
        if (ok) setShowOverlay(false);
      },
    });
    socketRef.current = client;
    return () => {
      stopSenses();
      client.disconnect();
    };
  }, []);

  const stopSenses = () => {
    for (const s of subsRef.current) s.remove();
    subsRef.current = [];
    void RobotSenses.stopAudio().catch(() => {});
    void RobotSenses.stopCamera().catch(() => {});
    try {
      RobotSenses.stopMotion();
    } catch {
      // simulator fallback
    }
    setSensesOn(false);
  };

  const startSenses = async () => {
    try {
      const mic = await RobotSenses.requestMicrophonePermission();
      const cam = await RobotSenses.requestCameraPermission();
      if (mic !== "granted" || cam !== "granted") {
        setStatusNote(`Permissions needed (mic=${mic}, cam=${cam})`);
        return;
      }
      subsRef.current = [
        RobotSenses.addListener("onMicAudio", (ev) => {
          socketRef.current?.send({
            type: "audio_chunk",
            ts_ms: Date.now(),
            pcm16_b64: ev.data,
            sample_rate: 16000,
          });
        }),
        RobotSenses.addListener("onVisionFrame", (ev) => {
          socketRef.current?.send({
            type: "vision_frame",
            ts_ms: Date.now(),
            jpeg_b64: ev.jpeg_b64,
            width: ev.width,
            height: ev.height,
          });
        }),
        RobotSenses.addListener("onPhoneImu", (ev) => {
          socketRef.current?.send({
            type: "phone_imu",
            ts_ms: Date.now(),
            imu: ev,
          });
        }),
      ];
      await RobotSenses.startAudio({ micSampleRate: 16000, chunkMs: 40, echoCancellation: true });
      await RobotSenses.startCamera({ fps: 3, width: 320, height: 240 });
      RobotSenses.startMotion(10);
      setSensesOn(true);
      setStatusNote("Native Eyes, Echo-Cancelled Ears & IMU streaming");
    } catch (err) {
      setStatusNote(`Senses error: ${(err as Error).message}`);
    }
  };

  const handleConnect = () => {
    void AsyncStorage.setItem(STORAGE_HOST_KEY, host);
    socketRef.current?.connect(host);
    setStatusNote(`Connecting to ${host}…`);
  };

  const handleTeach = () => {
    const trimmed = teachLabel.trim();
    if (!trimmed) return;
    socketRef.current?.send({
      type: "user_event",
      ts_ms: Date.now(),
      event: "teach_label",
      payload: trimmed,
    });
    setTeachLabel("");
  };

  return (
    <Pressable
      style={styles.root}
      onPress={() => {
        socketRef.current?.send({ type: "user_event", ts_ms: Date.now(), event: "tap" });
        setShowOverlay((v) => !v);
      }}
    >
      <FaceView state={faceState} />
      {showOverlay && (
        <View
          style={[
            styles.overlay,
            {
              left: Math.max(insets.left, 16),
              right: Math.max(insets.right, 16),
              bottom: Math.max(insets.bottom, 12),
            },
          ]}
        >
          <View style={styles.panel}>
            <Text style={styles.title}>
              LOOI Brain Head · {connected ? "Live" : "Offline"} · K={faceState.cognitive.loop_depth}/
              {faceState.cognitive.max_loops}
            </Text>
            <Text style={styles.note}>{statusNote}</Text>
            <View style={styles.row}>
              <TextInput
                style={styles.input}
                value={host}
                onChangeText={setHost}
                placeholder="192.168.1.10:8000"
                placeholderTextColor="#64748b"
                autoCapitalize="none"
                autoCorrect={false}
              />
              <Pressable style={styles.btn} onPress={handleConnect}>
                <Text style={styles.btnText}>{connected ? "Reconnect" : "Connect"}</Text>
              </Pressable>
              <Pressable
                style={styles.btn}
                onPress={() => (sensesOn ? stopSenses() : void startSenses())}
              >
                <Text style={styles.btnText}>{sensesOn ? "Stop Senses" : "Start Eyes & Ears"}</Text>
              </Pressable>
            </View>
            <View style={styles.row}>
              <TextInput
                style={styles.input}
                value={teachLabel}
                onChangeText={setTeachLabel}
                placeholder="Teach object label (e.g. red mug)"
                placeholderTextColor="#64748b"
              />
              <Pressable style={styles.btn} onPress={handleTeach}>
                <Text style={styles.btnText}>Teach</Text>
              </Pressable>
              <Pressable
                style={styles.btn}
                onPress={() =>
                  socketRef.current?.send({
                    type: "user_event",
                    ts_ms: Date.now(),
                    event: "sleep_toggle",
                  })
                }
              >
                <Text style={styles.btnText}>Sleep</Text>
              </Pressable>
            </View>
          </View>
        </View>
      )}
    </Pressable>
  );
}

const styles = StyleSheet.create({
  root: { flex: 1, backgroundColor: "#05070d" },
  overlay: { position: "absolute", alignItems: "center" },
  panel: {
    width: "100%",
    maxWidth: 640,
    backgroundColor: "rgba(11, 17, 30, 0.94)",
    borderColor: "rgba(125, 249, 255, 0.3)",
    borderWidth: 1,
    borderRadius: 14,
    padding: 12,
    gap: 8,
  },
  title: { color: "#7df9ff", fontSize: 15, fontWeight: "700" },
  note: { color: "#94a3b8", fontSize: 12 },
  row: { flexDirection: "row", gap: 8, alignItems: "center" },
  input: {
    flex: 1,
    backgroundColor: "#020617",
    color: "#f8fafc",
    borderColor: "#334155",
    borderWidth: 1,
    borderRadius: 8,
    paddingHorizontal: 10,
    paddingVertical: 7,
    fontSize: 13,
  },
  btn: {
    backgroundColor: "#162a45",
    borderColor: "#38bdf8",
    borderWidth: 1,
    borderRadius: 8,
    paddingHorizontal: 12,
    paddingVertical: 8,
  },
  btnText: { color: "#e0f2fe", fontSize: 12, fontWeight: "600" },
});
