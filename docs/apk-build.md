# Build APK (Expo EAS)

## 1) Install dependencies

```powershell
cd mobile
npm install
npm install -g eas-cli
```

## 2) Configure API URL

Create `mobile/.env`:

```env
EXPO_PUBLIC_API_BASE_URL=https://your-service.onrender.com
```

## 3) Login and configure EAS

```powershell
eas login
eas build:configure
```

## 4) Build preview APK

```powershell
eas build --platform android --profile preview
```

When build finishes, download and install the generated `.apk` on your Android device.

