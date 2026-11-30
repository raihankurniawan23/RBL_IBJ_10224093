#include <Wire.h>
#include <WiFi.h>
#include <HTTPClient.h>
#include <ArduinoJson.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <DHT.h>

// --- Konfigurasi Wi-Fi & Server Laptop ---
const char* ssid = "ty";
const char* password = "ternalheater24";
// PASTIKAN IP INI SAMA PERSIS DENGAN IPv4 WI-FI LAPTOP DI ipconfig!
const char* serverUrl = "http://10.240.161.226:5000/send_data"; 

// --- Konfigurasi OLED ---
#define SCREEN_WIDTH 128 
#define SCREEN_HEIGHT 64 
#define OLED_RESET    -1 
#define SCREEN_ADDRESS 0x3C 
Adafruit_SSD1306 display(SCREEN_WIDTH, SCREEN_HEIGHT, &Wire, OLED_RESET);

// --- Konfigurasi Pin ---
#define DHTPIN 4       
#define LDRPIN 34      
#define BUZZER_PIN 15  
#define RELAY_LAMPU 18 
#define RELAY_KIPAS 19 

#define DHTTYPE DHT11  
DHT dht(DHTPIN, DHTTYPE);

// --- BITMAP LOGO IKON (16x16 Pixel) ---
const unsigned char icon_power [] PROGMEM = {
  0x01, 0x80, 0x01, 0x80, 0x09, 0x90, 0x19, 0x98, 0x31, 0x8c, 0x61, 0x86, 0x41, 0x82, 0xc1, 0x83,
  0xc0, 0x03, 0xc0, 0x03, 0x40, 0x02, 0x60, 0x06, 0x30, 0x0c, 0x18, 0x18, 0x0f, 0xf0, 0x03, 0xc0
};

const unsigned char icon_temp [] PROGMEM = {
  0x03, 0x80, 0x04, 0x40, 0x04, 0x40, 0x04, 0x40, 0x04, 0x40, 0x05, 0x40, 0x05, 0x40, 0x05, 0x40,
  0x09, 0x20, 0x13, 0x90, 0x17, 0xd0, 0x17, 0xd0, 0x13, 0x90, 0x08, 0x20, 0x07, 0xc0, 0x00, 0x00
};

const unsigned char icon_light [] PROGMEM = {
  0x01, 0x80, 0x20, 0x04, 0x13, 0xc8, 0x04, 0x20, 0x08, 0x10, 0x48, 0x12, 0x08, 0x10, 0x04, 0x20,
  0x13, 0xc8, 0x21, 0x84, 0x01, 0x80, 0x03, 0xc0, 0x01, 0x80, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00
};

bool oledTersedia = false;
bool sistemAktif = false;
int cmdLampu = 0;
int cmdKipas = 0;
bool isBuzzerTelahBunyi = false;
const float BATAS_SUHU_PANAS = 29.5;

void tampilkanLayarOffline() {
  if (!oledTersedia) return;
  display.clearDisplay();
  display.drawBitmap(56, 4, icon_power, 16, 16, SSD1306_WHITE);
  display.setTextSize(2);
  display.setTextColor(SSD1306_WHITE);
  display.setCursor(22, 26);
  display.println("OFFLINE");
  display.setTextSize(1);
  display.setCursor(10, 50);
  display.println("Aktifkan via Telegram");
  display.display();
}

void tampilkanLayarAktif(float suhu, String statusCahaya) {
  if (!oledTersedia) return;
  display.clearDisplay();
  display.setTextColor(SSD1306_WHITE);

  display.drawBitmap(2, 4, icon_temp, 16, 16, SSD1306_WHITE);
  display.setTextSize(2);
  display.setCursor(24, 5);
  display.print(suhu, 1);
  display.setTextSize(1);
  display.print(" o");
  display.setTextSize(2);
  display.println("C");

  display.drawLine(0, 24, 128, 24, SSD1306_WHITE);

  display.drawBitmap(2, 28, icon_light, 16, 16, SSD1306_WHITE);
  display.setTextSize(1);
  display.setCursor(24, 32);
  display.print("Cahaya: ");
  display.println(statusCahaya);

  display.fillRect(0, 48, 128, 16, SSD1306_WHITE);
  display.setTextColor(SSD1306_BLACK);
  display.setTextSize(1);
  display.setCursor(6, 52);
  display.print("LAMPU:");
  display.print(cmdLampu == 1 ? "ON " : "OFF");
  display.print(" | KIPAS:");
  display.print(cmdKipas == 1 ? "ON" : "OFF");

  display.display();
}

void setup() {
  Serial.begin(115200);
  delay(2000); // Jeda 2 detik agar Serial Monitor sempat terbuka & terbaca
  Serial.println("\n=== BOOTING ESP32 MEJA PINTAR ===");

  pinMode(BUZZER_PIN, OUTPUT);
  pinMode(RELAY_LAMPU, OUTPUT);
  pinMode(RELAY_KIPAS, OUTPUT);

  digitalWrite(BUZZER_PIN, LOW); 
  digitalWrite(RELAY_LAMPU, HIGH); 
  digitalWrite(RELAY_KIPAS, HIGH); 

  dht.begin();
  Wire.begin(21, 22); // SDA = 21, SCL = 22

  if(!display.begin(SSD1306_SWITCHCAPVCC, SCREEN_ADDRESS)) {
    Serial.println("[WARNING] OLED tidak terdeteksi di 0x3C! Program tetap lanjut tanpa OLED.");
    oledTersedia = false;
  } else {
    Serial.println("[OK] OLED 128x64 berhasil diinisialisasi.");
    oledTersedia = true;
    display.clearDisplay();
    display.setTextSize(1);
    display.setTextColor(SSD1306_WHITE);
    display.setCursor(10, 20);
    display.println("Menghubungkan Wi-Fi");
    display.setCursor(10, 35);
    display.display();
  }

  Serial.print("[WIFI] Menghubungkan ke: ");
  Serial.println(ssid);
  WiFi.begin(ssid, password);

  int percobaan = 0;
  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
    if (oledTersedia) {
      display.print(".");
      display.display();
    }
    percobaan++;
    if (percobaan > 30) { // Jika 15 detik gagal, cetak peringatan
      Serial.println("\n[ERROR] Gagal konek Wi-Fi! Pastikan Hotspot HP pakai pita 2.4 GHz & password benar.");
      percobaan = 0;
    }
  }

  Serial.println("\n[OK] Wi-Fi Terhubung!");
  Serial.print("[INFO] IP ESP32: ");
  Serial.println(WiFi.localIP());
  Serial.print("[INFO] Target Server Laptop: ");
  Serial.println(serverUrl);

  tampilkanLayarOffline();
}

void loop() {
  delay(3000);

  float suhu = dht.readTemperature();
  int nilaiLDR = analogRead(LDRPIN);

  if (isnan(suhu)) {
    Serial.println("[WARNING] Gagal membaca sensor DHT11! Cek kabel pin D4.");
    suhu = 25.0; // Nilai fallback sementara agar komunikasi HTTP tetap jalan
  }

  String statusCahaya = (nilaiLDR > 2000) ? "REDUP" : "TERANG";

  if (WiFi.status() == WL_CONNECTED) {
    HTTPClient http;
    http.begin(serverUrl);
    http.addHeader("Content-Type", "application/json");

    String jsonPayload = "{\"suhu\":" + String(suhu, 2) + ",\"cahaya\":" + String(nilaiLDR) + "}";
    Serial.print("[KIRIM] ");
    Serial.println(jsonPayload);

    int httpResponseCode = http.POST(jsonPayload);

    if (httpResponseCode == 200) {
      String response = http.getString();
      Serial.print("[BALASAN SERVER] ");
      Serial.println(response);

      StaticJsonDocument<256> doc;
      DeserializationError error = deserializeJson(doc, response);

      if (!error) {
        sistemAktif = doc["aktif"];
        cmdLampu = doc["lampu"];
        cmdKipas = doc["kipas"];
      } else {
        Serial.print("[ERROR JSON] ");
        Serial.println(error.c_str());
      }
    } else {
      Serial.print("[GAGAL HTTP] Kode/Error: ");
      Serial.print(httpResponseCode);
      Serial.print(" -> ");
      Serial.println(http.errorToString(httpResponseCode));
    }
    http.end();
  } else {
    Serial.println("[WARNING] Koneksi Wi-Fi terputus!");
  }

  // Eksekusi Tampilan & Relay
  if (!sistemAktif) {
    digitalWrite(RELAY_LAMPU, HIGH);
    digitalWrite(RELAY_KIPAS, HIGH);
    isBuzzerTelahBunyi = false;
    tampilkanLayarOffline();
  } else {
    digitalWrite(RELAY_LAMPU, (cmdLampu == 1) ? LOW : HIGH);
    digitalWrite(RELAY_KIPAS, (cmdKipas == 1) ? LOW : HIGH);

    if (suhu >= BATAS_SUHU_PANAS) {
      if (!isBuzzerTelahBunyi) {
        digitalWrite(BUZZER_PIN, HIGH);
        delay(250);
        digitalWrite(BUZZER_PIN, LOW);
        isBuzzerTelahBunyi = true;
      }
    } else {
      isBuzzerTelahBunyi = false;
    }

    tampilkanLayarAktif(suhu, statusCahaya);
  }
}