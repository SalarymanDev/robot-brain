import { StatusBar } from "expo-status-bar";
import { SafeAreaProvider } from "react-native-safe-area-context";
import { HeadApp } from "./src/HeadApp";

export default function App() {
  return (
    <SafeAreaProvider>
      <StatusBar hidden />
      <HeadApp />
    </SafeAreaProvider>
  );
}
