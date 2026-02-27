import AsyncStorage from "@react-native-async-storage/async-storage";
import { LinearGradient } from "expo-linear-gradient";
import { StatusBar } from "expo-status-bar";
import React from "react";
import {
  ActivityIndicator,
  Animated,
  Pressable,
  SafeAreaView,
  ScrollView,
  StyleSheet,
  Text,
  View,
} from "react-native";

type PredictMode = "predictive" | "explore";

type PredictResponse = {
  numbers: number[];
  evenCount: number;
  oddCount: number;
  source: string;
  modelContrib: {
    rank1: number;
    rank2: number;
    rank3: number;
  };
  generatedAt: string;
};

type SavedGame = {
  id: string;
  numbers: number[];
  date: string;
  source: string;
};

const STORAGE_KEY = "lotomodel_saved_games_v1";
const API_BASE_URL = (
  process.env.EXPO_PUBLIC_API_BASE_URL ?? "http://10.0.2.2:8000"
).replace(/\/$/, "");
const ALL_NUMBERS = Array.from({ length: 100 }, (_, i) => i);

function fmt(n: number): string {
  return String(n).padStart(2, "0");
}

function nowSeed(): number {
  return Math.floor(Date.now() % 2_147_483_647);
}

function sanitizeNumbers(numbers: number[]): number[] {
  const unique = Array.from(
    new Set(numbers.filter((n) => Number.isInteger(n) && n >= 0 && n <= 99)),
  );
  return unique.sort((a, b) => a - b);
}

function mulberry32(seed: number): () => number {
  let t = seed >>> 0;
  return () => {
    t += 0x6d2b79f5;
    let x = Math.imul(t ^ (t >>> 15), 1 | t);
    x ^= x + Math.imul(x ^ (x >>> 7), 61 | x);
    return ((x ^ (x >>> 14)) >>> 0) / 4294967296;
  };
}

function randomNormal(rng: () => number): number {
  const u1 = Math.max(rng(), 1e-12);
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

function sortByScore(candidates: number[], scores: number[]): number[] {
  return [...candidates].sort((a, b) => scores[b] - scores[a]);
}

function buildDecadeOption(
  decadeNumbers: number[],
  scores: number[],
  evenTake: number,
): { score: number; picks: number[] } {
  const oddTake = 5 - evenTake;
  const evens = decadeNumbers.filter((n) => n % 2 === 0);
  const odds = decadeNumbers.filter((n) => n % 2 !== 0);
  const topEvens = sortByScore(evens, scores).slice(0, evenTake);
  const topOdds = sortByScore(odds, scores).slice(0, oddTake);
  const picks = [...topEvens, ...topOdds];
  const score = picks.reduce((acc, n) => acc + scores[n], 0);
  return { score, picks };
}

function selectBalancedNumbers(
  baseScores: number[],
  seed: number,
  mode: PredictMode,
): number[] {
  if (baseScores.length !== 100) {
    throw new Error("Expected 100 scores.");
  }

  const rng = mulberry32(seed);
  const scores = [...baseScores];
  for (let i = 0; i < scores.length; i += 1) {
    if (mode === "explore") {
      scores[i] += randomNormal(rng) * 0.01;
    }
    scores[i] += randomNormal(rng) * 1e-10;
  }

  const decades = Array.from({ length: 10 }, (_, decade) =>
    Array.from({ length: 10 }, (_v, i) => decade * 10 + i),
  );

  let dpScores: Record<number, number> = { 0: 0 };
  let dpPaths: Record<number, number[][]> = { 0: [] };

  for (const decadeNumbers of decades) {
    const nextScores: Record<number, number> = {};
    const nextPaths: Record<number, number[][]> = {};
    const options = Array.from({ length: 6 }, (_v, evenTake) =>
      buildDecadeOption(decadeNumbers, scores, evenTake),
    );

    for (const [evensStr, scoreSoFar] of Object.entries(dpScores)) {
      const evensSoFar = Number(evensStr);
      for (let evenTake = 0; evenTake <= 5; evenTake += 1) {
        const evensNew = evensSoFar + evenTake;
        if (evensNew > 25) {
          continue;
        }
        const candidateScore = scoreSoFar + options[evenTake].score;
        if (nextScores[evensNew] === undefined || candidateScore > nextScores[evensNew]) {
          nextScores[evensNew] = candidateScore;
          nextPaths[evensNew] = [...dpPaths[evensSoFar], options[evenTake].picks];
        }
      }
    }

    dpScores = nextScores;
    dpPaths = nextPaths;
  }

  const selected = dpPaths[25];
  if (!selected) {
    throw new Error("Unable to satisfy balancing constraints.");
  }
  const flattened = selected.flat().sort((a, b) => a - b);
  if (flattened.length !== 50 || new Set(flattened).size !== 50) {
    throw new Error("Balanced selector returned invalid result.");
  }
  return flattened;
}

function localFallback(seed: number, mode: PredictMode): number[] {
  const rng = mulberry32(seed + 17);
  const randomScores = Array.from({ length: 100 }, () => rng());
  return selectBalancedNumbers(randomScores, seed + 91, mode);
}

async function fetchPredict(seed: number, mode: PredictMode): Promise<PredictResponse> {
  if (!API_BASE_URL) {
    throw new Error("EXPO_PUBLIC_API_BASE_URL is empty.");
  }

  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 8_000);

  try {
    const response = await fetch(`${API_BASE_URL}/v1/predict`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ seed, mode, numbersPerGame: 50 }),
      signal: controller.signal,
    });
    const payload = await response.json();
    if (!response.ok) {
      const detail =
        typeof payload?.detail === "string"
          ? payload.detail
          : `API request failed with HTTP ${response.status}`;
      throw new Error(detail);
    }
    return payload as PredictResponse;
  } finally {
    clearTimeout(timeout);
  }
}

export default function App(): React.JSX.Element {
  const [mode, setMode] = React.useState<PredictMode>("predictive");
  const [numbers, setNumbers] = React.useState<number[]>([]);
  const [source, setSource] = React.useState<string>("");
  const [savedGames, setSavedGames] = React.useState<SavedGame[]>([]);
  const [busy, setBusy] = React.useState<boolean>(false);
  const [error, setError] = React.useState<string>("");
  const [notice, setNotice] = React.useState<string>("");

  const fadeAnim = React.useRef(new Animated.Value(0)).current;

  React.useEffect(() => {
    Animated.timing(fadeAnim, {
      toValue: 1,
      duration: 500,
      useNativeDriver: true,
    }).start();
  }, [fadeAnim]);

  React.useEffect(() => {
    const loadSavedGames = async () => {
      try {
        const raw = await AsyncStorage.getItem(STORAGE_KEY);
        if (!raw) {
          return;
        }
        const parsed = JSON.parse(raw);
        if (Array.isArray(parsed)) {
          setSavedGames(parsed as SavedGame[]);
        }
      } catch (_error) {
        setSavedGames([]);
      }
    };
    void loadSavedGames();
  }, []);

  React.useEffect(() => {
    void AsyncStorage.setItem(STORAGE_KEY, JSON.stringify(savedGames));
  }, [savedGames]);

  const selectedSet = React.useMemo(() => new Set(numbers), [numbers]);
  const evenCount = React.useMemo(
    () => numbers.filter((n) => n % 2 === 0).length,
    [numbers],
  );
  const oddCount = numbers.length - evenCount;

  const handleGenerate = async () => {
    const seed = nowSeed();
    setBusy(true);
    setError("");
    setNotice("");

    try {
      const prediction = await fetchPredict(seed, mode);
      const generated = sanitizeNumbers(prediction.numbers);
      if (generated.length !== 50) {
        throw new Error("API returned invalid game length.");
      }
      setNumbers(generated);
      setSource(prediction.source);
      setNotice("Jogo gerado em modo IA.");
    } catch (fetchError) {
      const fallback = localFallback(seed, mode);
      setNumbers(fallback);
      setSource("offline_fallback");
      setNotice("Modo offline ativo: geracao local balanceada.");
      if (fetchError instanceof Error) {
        setError(fetchError.message);
      } else {
        setError("Nao foi possivel usar a API.");
      }
    } finally {
      setBusy(false);
    }
  };

  const handleSave = () => {
    if (numbers.length !== 50) {
      return;
    }
    const game: SavedGame = {
      id: `${Date.now()}-${Math.floor(Math.random() * 1_000_000)}`,
      numbers: [...numbers],
      date: new Date().toLocaleString("pt-BR"),
      source: source || "offline_fallback",
    };
    setSavedGames((prev) => [game, ...prev].slice(0, 80));
    setNotice("Jogo salvo no celular.");
  };

  const handleLoadGame = (id: string) => {
    const found = savedGames.find((g) => g.id === id);
    if (!found) {
      return;
    }
    setNumbers([...found.numbers]);
    setSource(found.source);
    setNotice("Jogo carregado do historico.");
  };

  const handleRemoveGame = (id: string) => {
    setSavedGames((prev) => prev.filter((g) => g.id !== id));
  };

  return (
    <LinearGradient
      colors={["#031A31", "#0A3A5A", "#177A73"]}
      start={{ x: 0.1, y: 0.1 }}
      end={{ x: 0.9, y: 0.95 }}
      style={styles.background}
    >
      <StatusBar style="light" />
      <SafeAreaView style={styles.safeArea}>
        <Animated.View
          style={{
            flex: 1,
            opacity: fadeAnim,
            transform: [
              {
                translateY: fadeAnim.interpolate({
                  inputRange: [0, 1],
                  outputRange: [22, 0],
                }),
              },
            ],
          }}
        >
          <ScrollView contentContainerStyle={styles.content} showsVerticalScrollIndicator={false}>
            <View style={styles.header}>
              <Text style={styles.heroTag}>Lotomodel IA</Text>
              <Text style={styles.title}>Gerador de Palpites Lotomania</Text>
              <Text style={styles.subtitle}>
                Gere combinacoes inteligentes de 50 numeros entre 00 e 99.
              </Text>
            </View>

            <View style={styles.card}>
              <View style={styles.rowBetween}>
                <Text style={styles.sectionTitle}>Seus Numeros da Sorte</Text>
                <View style={styles.modeWrap}>
                  <Pressable
                    style={[
                      styles.modeChip,
                      mode === "predictive" ? styles.modeChipActive : styles.modeChipInactive,
                    ]}
                    onPress={() => setMode("predictive")}
                  >
                    <Text style={styles.modeChipText}>Preditivo</Text>
                  </Pressable>
                  <Pressable
                    style={[
                      styles.modeChip,
                      mode === "explore" ? styles.modeChipActive : styles.modeChipInactive,
                    ]}
                    onPress={() => setMode("explore")}
                  >
                    <Text style={styles.modeChipText}>Explore</Text>
                  </Pressable>
                </View>
              </View>

              <View style={styles.buttonRow}>
                <Pressable
                  style={[styles.buttonBase, styles.saveButton, numbers.length !== 50 && styles.buttonDisabled]}
                  onPress={handleSave}
                  disabled={numbers.length !== 50}
                >
                  <Text style={styles.buttonText}>Salvar</Text>
                </Pressable>
                <Pressable
                  style={[styles.buttonBase, styles.generateButton, busy && styles.buttonDisabled]}
                  onPress={handleGenerate}
                  disabled={busy}
                >
                  {busy ? (
                    <ActivityIndicator color="#ffffff" size="small" />
                  ) : (
                    <Text style={styles.buttonText}>Gerar Palpite</Text>
                  )}
                </Pressable>
              </View>

              {numbers.length === 0 ? (
                <View style={styles.emptyState}>
                  <Text style={styles.emptyStateText}>
                    Toque em "Gerar Palpite" para criar a combinacao.
                  </Text>
                </View>
              ) : (
                <View style={styles.gridWrap}>
                  {numbers.map((num) => (
                    <View key={num} style={styles.selectedBall}>
                      <Text style={styles.selectedBallText}>{fmt(num)}</Text>
                    </View>
                  ))}
                </View>
              )}

              {numbers.length > 0 ? (
                <View style={styles.statsRow}>
                  <View style={styles.statCard}>
                    <Text style={styles.statLabel}>Pares</Text>
                    <Text style={styles.statValue}>{evenCount}</Text>
                  </View>
                  <View style={styles.statCard}>
                    <Text style={styles.statLabel}>Impares</Text>
                    <Text style={styles.statValue}>{oddCount}</Text>
                  </View>
                  <View style={styles.statCard}>
                    <Text style={styles.statLabel}>Total</Text>
                    <Text style={styles.statValue}>50</Text>
                  </View>
                </View>
              ) : null}

              {source ? <Text style={styles.metaText}>Fonte: {source}</Text> : null}
              {notice ? <Text style={styles.noticeText}>{notice}</Text> : null}
              {error ? <Text style={styles.errorText}>{error}</Text> : null}
            </View>

            <View style={styles.card}>
              <Text style={styles.sectionTitle}>Tabela de Numeros (00-99)</Text>
              <View style={styles.tableWrap}>
                {ALL_NUMBERS.map((num) => {
                  const active = selectedSet.has(num);
                  return (
                    <View
                      key={num}
                      style={[styles.tableCell, active ? styles.tableCellActive : styles.tableCellInactive]}
                    >
                      <Text style={[styles.tableCellText, active && styles.tableCellTextActive]}>{fmt(num)}</Text>
                    </View>
                  );
                })}
              </View>
            </View>

            <View style={styles.card}>
              <Text style={styles.sectionTitle}>Jogos Salvos</Text>
              {savedGames.length === 0 ? (
                <Text style={styles.emptySavedText}>Nenhum jogo salvo ainda.</Text>
              ) : (
                <View style={styles.savedList}>
                  {savedGames.map((game) => (
                    <View key={game.id} style={styles.savedCard}>
                      <View style={styles.rowBetween}>
                        <View>
                          <Text style={styles.savedDate}>{game.date}</Text>
                          <Text style={styles.savedSource}>{game.source}</Text>
                        </View>
                        <Pressable onPress={() => handleRemoveGame(game.id)}>
                          <Text style={styles.removeText}>Remover</Text>
                        </Pressable>
                      </View>
                      <View style={styles.savedPreview}>
                        {game.numbers.slice(0, 10).map((num) => (
                          <View key={`${game.id}-${num}`} style={styles.previewChip}>
                            <Text style={styles.previewChipText}>{fmt(num)}</Text>
                          </View>
                        ))}
                      </View>
                      <Pressable style={styles.loadButton} onPress={() => handleLoadGame(game.id)}>
                        <Text style={styles.loadButtonText}>Carregar Jogo</Text>
                      </Pressable>
                    </View>
                  ))}
                </View>
              )}
            </View>

            <View style={styles.card}>
              <Text style={styles.sectionTitle}>Como Funciona a Lotomania?</Text>
              <View style={styles.infoBlock}>
                <Text style={styles.infoTitle}>1. Numeros</Text>
                <Text style={styles.infoText}>Escolha 50 numeros entre 00 e 99 para cada aposta.</Text>
              </View>
              <View style={styles.infoBlock}>
                <Text style={styles.infoTitle}>2. Premiacao</Text>
                <Text style={styles.infoText}>
                  Ganhe acertando 20, 19, 18, 17, 16, 15 ou nenhum numero.
                </Text>
              </View>
              <View style={styles.infoBlock}>
                <Text style={styles.infoTitle}>3. Dica</Text>
                <Text style={styles.infoText}>
                  No modo offline, o app usa uma regra balanceada local para nao parar de funcionar.
                </Text>
              </View>
            </View>
          </ScrollView>
        </Animated.View>
      </SafeAreaView>
    </LinearGradient>
  );
}

const styles = StyleSheet.create({
  background: {
    flex: 1,
  },
  safeArea: {
    flex: 1,
  },
  content: {
    paddingHorizontal: 14,
    paddingTop: 14,
    paddingBottom: 24,
    gap: 14,
  },
  header: {
    marginBottom: 4,
    gap: 6,
  },
  heroTag: {
    alignSelf: "flex-start",
    backgroundColor: "rgba(255, 255, 255, 0.16)",
    color: "#D6F6FF",
    paddingHorizontal: 10,
    paddingVertical: 4,
    borderRadius: 999,
    fontSize: 12,
    fontFamily: "sans-serif-condensed",
    letterSpacing: 0.9,
  },
  title: {
    color: "#F1FBFF",
    fontSize: 31,
    lineHeight: 36,
    fontFamily: "sans-serif-condensed",
    fontWeight: "700",
  },
  subtitle: {
    color: "#BEE8F6",
    fontSize: 14,
    lineHeight: 20,
  },
  card: {
    borderRadius: 18,
    borderWidth: 1,
    borderColor: "rgba(255, 255, 255, 0.14)",
    backgroundColor: "rgba(2, 12, 22, 0.28)",
    padding: 14,
    gap: 12,
  },
  sectionTitle: {
    color: "#F5FDFF",
    fontSize: 20,
    fontWeight: "700",
    fontFamily: "sans-serif-condensed",
  },
  rowBetween: {
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "center",
    gap: 10,
  },
  modeWrap: {
    flexDirection: "row",
    gap: 8,
  },
  modeChip: {
    borderRadius: 999,
    paddingHorizontal: 11,
    paddingVertical: 7,
    borderWidth: 1,
  },
  modeChipActive: {
    borderColor: "#7AF2CD",
    backgroundColor: "rgba(25, 121, 111, 0.7)",
  },
  modeChipInactive: {
    borderColor: "rgba(255, 255, 255, 0.2)",
    backgroundColor: "rgba(5, 20, 35, 0.45)",
  },
  modeChipText: {
    color: "#ECFBFF",
    fontSize: 12,
    fontWeight: "700",
  },
  buttonRow: {
    flexDirection: "row",
    gap: 10,
  },
  buttonBase: {
    flex: 1,
    borderRadius: 12,
    paddingVertical: 12,
    alignItems: "center",
    justifyContent: "center",
    minHeight: 46,
  },
  buttonText: {
    color: "#F9FDFF",
    fontSize: 15,
    fontWeight: "700",
    letterSpacing: 0.2,
  },
  saveButton: {
    backgroundColor: "#16926E",
  },
  generateButton: {
    backgroundColor: "#F26D36",
  },
  buttonDisabled: {
    opacity: 0.62,
  },
  emptyState: {
    borderWidth: 1,
    borderColor: "rgba(255, 255, 255, 0.14)",
    borderRadius: 12,
    padding: 16,
    backgroundColor: "rgba(255, 255, 255, 0.05)",
  },
  emptyStateText: {
    color: "#C9ECF7",
    textAlign: "center",
    lineHeight: 20,
  },
  gridWrap: {
    flexDirection: "row",
    flexWrap: "wrap",
    marginHorizontal: -3,
  },
  selectedBall: {
    width: "10%",
    paddingHorizontal: 3,
    paddingVertical: 3,
  },
  selectedBallText: {
    textAlign: "center",
    backgroundColor: "#FFC13A",
    color: "#092A3B",
    paddingVertical: 7,
    borderRadius: 8,
    fontWeight: "800",
    fontFamily: "monospace",
    fontSize: 13,
  },
  statsRow: {
    flexDirection: "row",
    gap: 8,
  },
  statCard: {
    flex: 1,
    borderRadius: 12,
    backgroundColor: "rgba(255, 255, 255, 0.08)",
    paddingVertical: 10,
    alignItems: "center",
  },
  statLabel: {
    color: "#BDE7F8",
    fontSize: 12,
  },
  statValue: {
    color: "#FFFFFF",
    fontSize: 24,
    fontWeight: "700",
    fontFamily: "sans-serif-condensed",
  },
  metaText: {
    color: "#D1F5FD",
    fontSize: 12,
  },
  noticeText: {
    color: "#9CF3B9",
    fontSize: 12,
    lineHeight: 17,
  },
  errorText: {
    color: "#FFB6A8",
    fontSize: 12,
    lineHeight: 17,
  },
  tableWrap: {
    flexDirection: "row",
    flexWrap: "wrap",
    marginHorizontal: -2,
  },
  tableCell: {
    width: "10%",
    paddingHorizontal: 2,
    paddingVertical: 2,
  },
  tableCellInactive: {
    opacity: 0.9,
  },
  tableCellActive: {
    opacity: 1,
  },
  tableCellText: {
    textAlign: "center",
    backgroundColor: "rgba(255, 255, 255, 0.08)",
    color: "#9DD5E7",
    paddingVertical: 8,
    borderRadius: 7,
    fontSize: 11,
    fontWeight: "700",
    fontFamily: "monospace",
  },
  tableCellTextActive: {
    backgroundColor: "#FFCC48",
    color: "#082236",
  },
  emptySavedText: {
    color: "#BEDFED",
    textAlign: "center",
    paddingVertical: 12,
  },
  savedList: {
    gap: 10,
  },
  savedCard: {
    borderRadius: 12,
    borderWidth: 1,
    borderColor: "rgba(255, 255, 255, 0.14)",
    backgroundColor: "rgba(4, 20, 34, 0.52)",
    padding: 10,
    gap: 8,
  },
  savedDate: {
    color: "#E5FAFF",
    fontSize: 12,
  },
  savedSource: {
    color: "#9BD2E2",
    fontSize: 11,
  },
  removeText: {
    color: "#FFB5A3",
    fontSize: 12,
    fontWeight: "700",
  },
  savedPreview: {
    flexDirection: "row",
    flexWrap: "wrap",
    marginHorizontal: -2,
  },
  previewChip: {
    width: "20%",
    paddingHorizontal: 2,
    paddingVertical: 2,
  },
  previewChipText: {
    textAlign: "center",
    backgroundColor: "rgba(253, 206, 90, 0.92)",
    color: "#082436",
    borderRadius: 6,
    paddingVertical: 5,
    fontFamily: "monospace",
    fontSize: 11,
    fontWeight: "700",
  },
  loadButton: {
    borderRadius: 10,
    backgroundColor: "#1276A1",
    paddingVertical: 9,
    alignItems: "center",
  },
  loadButtonText: {
    color: "#F4FDFF",
    fontSize: 13,
    fontWeight: "700",
  },
  infoBlock: {
    gap: 4,
  },
  infoTitle: {
    color: "#EFFFFF",
    fontSize: 14,
    fontWeight: "700",
  },
  infoText: {
    color: "#BFE1EE",
    fontSize: 13,
    lineHeight: 18,
  },
});
