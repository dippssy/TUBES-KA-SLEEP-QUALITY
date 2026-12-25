# Catatan Penjelasan Kode `sleep-quality.ipynb` (Sel 1 – Sel 9)

Dokumen ini berisi penjelasan lengkap **"Apa, Bagaimana, dan Baris Kode"** dari **Tahap 1 (Persiapan Data)**, **Tahap 2 (Analisis Data / EDA)**, **Tahap 3 (Pemodelan & Optimasi)**, sampai **Tahap 4 (Evaluasi)** sesuai alur kerja pada `revisi (1).png`, untuk membantu memahami kode dan makna output saat presentasi & demo program.

---

## SEL 1: INPUT — Load Data & Tangani `"None"`

### 1. Bagian `import` (Menyiapkan "Alat Kerja")
```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, mannwhitneyu, chi2_contingency
```
- **`pandas as pd`**: "Excel-nya Python" untuk membaca, membersihkan, dan mengolah data tabel (*DataFrame*). Disingkat `pd` biar ngetiknya singkat.
- **`numpy as np`**: Alat untuk hitungan angka/array matematika.
- **`matplotlib.pyplot as plt`**: Alat untuk membuat grafik (boxplot, bar chart, kurva, dll.).
- **`from scipy.stats import ...`**: Mengambil 3 fungsi statistik khusus untuk Tahap 2 (EDA):
  - `spearmanr` → hitung korelasi Spearman ($\rho$).
  - `mannwhitneyu` → uji beda 2 kelompok data angka (non-parametrik, tidak butuh asumsi distribusi normal).
  - `chi2_contingency` → uji hubungan antar data kategori (*Chi-Square*).

### 2. Membaca Data & Menangani `"None"`
```python
df_raw = pd.read_csv("Sleep_health_and_lifestyle_dataset.csv", keep_default_na=False)
```
- **`pd.read_csv(...)`**: Membaca file CSV menjadi tabel dan menyimpannya di variabel `df_raw` (*raw* = data mentah, sengaja tidak langsung diubah supaya data aslinya aman).
- **`keep_default_na=False`**: Kunci penanganan `"None"`:
  - Secara default, `pandas` otomatis mengubah kata `"None"` menjadi `NaN` (dianggap data kosong/hilang).
  - Padahal di kolom `Sleep Disorder`, `"None"` artinya **"tidak mengalami gangguan tidur"** (kategori valid!).
  - Dengan `keep_default_na=False`, teks `"None"` tetap dijaga sebagai `"None"` (bisa dilihat di tabel output baris 0–2, kolom `Sleep Disorder` tampil `None`, bukan `NaN`).

### 3. Mengecek Ukuran Data & Nilai Kosong
```python
print("Ukuran data awal:", df_raw.shape)
print("\nCek nilai kosong:")
print((df_raw == "").sum())
```
- **`df_raw.shape`**: Mengecek jumlah `(baris, kolom)`. Output `(374, 13)` → cocok dengan input di flowchart (374 baris, 13 kolom).
- **`(df_raw == "").sum()`**: Karena deteksi `NaN` bawaan tadi dimatikan, sel yang benar-benar kosong di CSV akan dibaca sebagai string kosong `""`. Perintah ini menghitung berapa banyak `""` di setiap kolom. Output semua `0` → bukti bahwa dataset **tidak memiliki *missing value***.

### 4. Menampilkan Contoh Data
```python
df_raw.head()
```
- Menampilkan 5 baris pertama (indeks 0–4) untuk pengecekan cepat. Dari output langsung terlihat 3 hal:
  1. `Blood Pressure` masih berbentuk teks `"126/83"` (akan dipecah di Sel 2).
  2. Baris indeks 1 & 2 (`Person ID` 2 & 3) persis kembar (akan dihapus di Sel 3).
  3. `Sleep Disorder` terbaca bersih sebagai `"None"` dan `"Sleep Apnea"`.

---

## SEL 2: Pembersihan Awal (BMI & Memecah Blood Pressure)

### 1. Menyalin Data Mentah
```python
df_clean = df_raw.copy()
```
- **`.copy()`**: Membuat salinan terpisah bernama `df_clean`. Semua proses pembersihan dilakukan di sini agar `df_raw` tetap utuh sebagai arsip.

### 2. Menyatukan Label BMI yang Bermakna Sama
```python
df_clean["BMI Category"] = df_clean["BMI Category"].replace({"Normal Weight": "Normal"})
```
- **`df_clean["BMI Category"]`**: Mengambil kolom `BMI Category`.
- **`.replace({"Normal Weight": "Normal"})`**: Mengganti setiap teks `"Normal Weight"` (21 baris) menjadi `"Normal"`. Kalau dibiarkan, model akan menganggapnya dua kategori berbeda padahal maknanya sama.

### 3. Memecah `Blood Pressure` Menjadi 2 Kolom Angka
```python
df_clean[["Systolic", "Diastolic"]] = (
    df_clean["Blood Pressure"].str.split("/", expand=True).astype(int)
)
df_clean = df_clean.drop(columns=["Blood Pressure"])
```
- **`.str.split("/", expand=True)`**: Memotong teks `"126/83"` pada tanda `/` menjadi 2 kolom terpisah (`"126"` dan `"83"`). Parameter `expand=True` mengubah hasil potongan menjadi 2 kolom tabel.
- **`.astype(int)`**: Mengubah teks `"126"` menjadi bilangan bulat `126`. Decision Tree hanya dapat membuat ambang batas (*threshold*) pada angka, bukan teks.
- **`df_clean[["Systolic", "Diastolic"]] = ...`**: Menyimpan angka atas ke kolom `Systolic` dan angka bawah ke `Diastolic`.
- **`.drop(columns=["Blood Pressure"])`**: Membuang kolom teks lama `Blood Pressure` karena sudah digantikan `Systolic` dan `Diastolic`.

### 4. Mengecek Hasil Pembersihan
```python
print("Kategori BMI setelah dirapikan:")
print(df_clean["BMI Category"].value_counts())
print("\nContoh hasil pecah Blood Pressure:")
df_clean[["Person ID", "BMI Category", "Systolic", "Diastolic", "Sleep Disorder"]].head()
```
- **`.value_counts()`**: Menghitung jumlah tiap kategori BMI. Output: `Normal` (216), `Overweight` (148), `Obese` (10) → total tetap 374.
- **Baris terakhir**: Menampilkan 5 baris pertama untuk memastikan `Systolic` dan `Diastolic` sudah berbentuk angka rapi (`126` dan `83` pada baris pertama).

---

## SEL 3: Deduplikasi Tahap 1 (`374 → 132 baris`)

### 1. Menentukan Kolom Pembanding
```python
cols_cek = [col for col in df_clean.columns if col != "Person ID"]
```
- **`df_clean.columns`**: Daftar seluruh nama kolom di tabel `df_clean`.
- **`[col for col in ... if col != "Person ID"]`**: Mengambil semua nama kolom **kecuali `Person ID`** (13 kolom).
- **Alasan**: `Person ID` selalu unik (`1..374`). Jika ikut dibandingkan, tidak akan ada baris yang terdeteksi kembar.

### 2. Menghapus Baris Kembar
```python
df_132 = df_clean.drop_duplicates(subset=cols_cek).reset_index(drop=True)
```
- **`.drop_duplicates(subset=cols_cek)`**: Menghapus baris yang isi ke-13 kolom pembandingnya 100% identik dengan baris sebelumnya (menyisakan kemunculan pertama saja).
- **`.reset_index(drop=True)`**: Merapikan ulang nomor indeks menjadi `0, 1, 2, ..., 131` agar tidak bolong. `drop=True` memastikan indeks lama tidak dijadikan kolom baru.
- `Person ID` tetap tersimpan di `df_132` supaya bisa dirujuk sebagai contoh kasus pada tahap EDA (seperti ID 342, 277, 86, 95).

### 3. Mencetak Ringkasan Jumlah Data
```python
print("Jumlah baris sebelum deduplikasi :", len(df_clean))
print("Jumlah baris duplikat dihapus    :", len(df_clean) - len(df_132))
print("Jumlah baris setelah deduplikasi :", len(df_132))
```
- **`len(...)`**: Menghitung jumlah baris.
- **Output**: 374 sebelum deduplikasi, **242 duplikat dihapus**, tersisa **132 data unik** untuk tahap EDA.

---

## SEL 4: EDA — Korelasi & Perbandingan Kelompok (`n = 132`)

### 1. Menghitung Korelasi Pearson & Spearman terhadap `Quality of Sleep`
```python
fitur_num = ["Stress Level", "Physical Activity Level", "Daily Steps", "Heart Rate",
             "Sleep Duration", "Age", "Systolic", "Diastolic"]
print("=== Korelasi terhadap Quality of Sleep (n=132) ===")
for f in fitur_num:
    r_p = df_132[f].corr(df_132["Quality of Sleep"])
    r_s, _ = spearmanr(df_132[f], df_132["Quality of Sleep"])
    print(f"{f:25s} | Pearson r = {r_p:+.3f} | Spearman rho = {r_s:+.3f}")
```
- **`fitur_num`**: Daftar 8 fitur numerik yang diuji korelasinya (nama kolom harus persis sesuai dataset, termasuk spasi seperti `"Daily Steps"`).
- **`for f in fitur_num:`**: Mengulang perhitungan untuk tiap fitur satu per satu.
- **`df_132[f].corr(df_132["Quality of Sleep"])`**: Menghitung **korelasi Pearson ($r$)** (kekuatan hubungan linier/garis lurus, rentang `-1` sampai `+1`).
- **`spearmanr(...)`**: Menghitung **korelasi Spearman ($\rho$)** (hubungan searah berbasis urutan/ranking, lebih cocok untuk skor ordinal seperti `Quality of Sleep`). Fungsi ini mengembalikan `(nilai_korelasi, p_value)`; tanda `_` dipakai untuk mengabaikan `p_value`.
- **`f"{f:25s} ... {r_p:+.3f}"`**: Format cetak supaya rata; `:25s` memberi lebar 25 karakter, `:+.3f` menampilkan tanda `+`/`-` dan 3 angka di belakang koma.
- **Makna output**:
  - `Stress Level`: $r = -0{,}884$, $\rho = -0{,}901$ (sangat kuat negatif: makin stres, kualitas tidur makin rendah).
  - `Sleep Duration`: $r = +0{,}869$, $\rho = +0{,}876$ (sangat kuat positif).
  - `Heart Rate`: $r = -0{,}660$, $\rho = -0{,}735$ (kuat negatif).
  - `Physical Activity Level` ($\rho = +0{,}278$) dan `Daily Steps` ($\rho = +0{,}149$) jauh lebih lemah.

### 2. Membuat Kolom Penanda Gangguan Tidur (`Has_Disorder`)
```python
df_132["Has_Disorder"] = (df_132["Sleep Disorder"] != "None").astype(int)
```
- **`df_132["Sleep Disorder"] != "None"`**: Menghasilkan `True` jika memiliki gangguan tidur (`Insomnia` atau `Sleep Apnea`) dan `False` jika `"None"`.
- **`.astype(int)`**: Mengubah `True/False` menjadi `1/0`.
- **Manfaat**: Rata-rata kolom biner ini × 100 langsung menghasilkan **persentase individu yang mengalami gangguan tidur**.

### 3. Ringkasan Perbandingan per BMI dan per Pekerjaan
```python
print(df_132.groupby("BMI Category").agg(
    jumlah=("Age", "count"),
    rata_durasi=("Sleep Duration", "mean"),
    rata_kualitas=("Quality of Sleep", "mean"),
    persen_gangguan=("Has_Disorder", lambda s: s.mean() * 100)
).round(2))
```
- **`.groupby("BMI Category")`**: Mengelompokkan 132 data berdasarkan kategori BMI (blok berikutnya berdasarkan `Occupation`).
- **`.agg(...)`**: Menghitung beberapa ringkasan sekaligus untuk tiap kelompok:
  - `jumlah`: banyaknya data per kelompok (`count`).
  - `rata_durasi` & `rata_kualitas`: rata-rata (`mean`).
  - `persen_gangguan`: `lambda s: s.mean() * 100` mengubah rata-rata nilai 0/1 menjadi persentase (%).
- **`.round(2)`**: Membulatkan angka menjadi 2 desimal.
- **Makna output**:
  - **BMI**: `Normal` (20,55% gangguan, kualitas 7,51), `Overweight` (71,15%, kualitas 6,77), `Obese` (100%, kualitas 6,29).
  - **Pekerjaan**: `Doctor` dan `Nurse` punya rata-rata durasi tidur hampir sama (7,05 vs 6,97 jam), tetapi proporsi gangguan tidur `Nurse` jauh lebih tinggi (68,97% vs 20,83%). Kelompok kecil seperti `Manager` (n=1) dan `Sales Representative` (n=1) dicatat sebagai keterbatasan data.

---

## SEL 5: Uji Statistik (Mann-Whitney & Chi-Square) + Boxplot

### 1. Menyaring Kelompok Durasi Tidur 6–7 Jam
```python
g67 = df_132[(df_132["Sleep Duration"] >= 6.0) & (df_132["Sleep Duration"] <= 7.0)]
sehat = g67[g67["Has_Disorder"] == 0]
gangguan = g67[g67["Has_Disorder"] == 1]
```
- Mengambil hanya baris dengan durasi tidur antara 6,0 hingga 7,0 jam (`&` berarti "dan", tiap kondisi wajib dalam tanda kurung) → diperoleh **55 individu**.
- Tujuannya mengendalikan durasi tidur agar bisa melihat fitur apa yang membedakan kelompok `sehat` (`Has_Disorder == 0`) dan `gangguan` (`Has_Disorder == 1`).

### 2. Uji Mann-Whitney U
```python
print(f"=== Uji Mann-Whitney (Durasi 6-7 jam, n={len(g67)}) ===")
for col in ["Systolic", "Diastolic", "Age", "Stress Level", "Heart Rate"]:
    stat, p = mannwhitneyu(sehat[col], gangguan[col])
    ket = "Signifikan (p < 0.05)" if p < 0.05 else "Tidak signifikan"
    print(f"{col:15s} | Sehat={sehat[col].mean():.1f}, Gangguan={gangguan[col].mean():.1f} | p={p:.4f} ({ket})")
```
- **`mannwhitneyu(a, b)`**: Menguji apakah perbedaan nilai antara 2 kelompok itu nyata secara statistik atau sekadar kebetulan (tanpa mensyaratkan distribusi normal). Mengembalikan statistik uji `stat` dan **p-value** `p`.
- **`ket = ... if p < 0.05 else ...`**: Penanda otomatis: jika `p < 0.05` maka berbeda signifikan.
- **Makna output**:
  - **Signifikan**: `Systolic` (127,2 vs 133,1; `p = 0,0001`), `Diastolic` (83,4 vs 88,2; `p = 0,0002`), dan `Age` (36,9 vs 42,2; `p = 0,0270`).
  - **Tidak signifikan**: `Stress Level` (`p = 0,5708`) dan `Heart Rate` (`p = 0,4628`) relatif sama pada kelompok durasi 6–7 jam ini.

### 3. Uji Chi-Square (BMI vs Gangguan Tidur)
```python
ct = pd.crosstab(df_132["BMI Category"], df_132["Has_Disorder"])
chi2, p_chi, _, _ = chi2_contingency(ct)
print(f"\n=== Uji Chi-Square BMI vs Gangguan Tidur (n=132) ===")
print(f"chi2 = {chi2:.3f}, p-value = {p_chi:.6f}")
```
- **`pd.crosstab(...)`**: Membuat tabel silang jumlah orang antara kategori `BMI` dan status `Has_Disorder` pada 132 data.
- **`chi2_contingency(ct)`**: Menguji keterkaitan dua variabel kategori. Mengembalikan 4 nilai; kita ambil `chi2` dan `p_chi`, dua sisanya diabaikan (`_`).
- **Makna output**: `chi2 = 40,608` dan `p-value = 0,000000` (`< 0,05`) → BMI berkaitan sangat signifikan dengan munculnya gangguan tidur *(dengan catatan jumlah kategori `Obese` kecil, n=7)*.

### 4. Visualisasi Boxplot
```python
df_132.boxplot(column="Quality of Sleep", by="Stress Level", figsize=(7, 4))
plt.title("Distribusi Quality of Sleep Berdasarkan Stress Level (n=132)")
plt.suptitle("")
plt.xlabel("Stress Level")
plt.ylabel("Quality of Sleep")
plt.show()
```
- **`.boxplot(column=..., by=...)`**: Menggambar 1 kotak sebaran `Quality of Sleep` untuk setiap `Stress Level` (memperlihatkan median, kuartil, dan outlier).
- **`figsize=(7, 4)`**: Mengatur ukuran grafik (lebar 7, tinggi 4 inci).
- **`plt.suptitle("")`**: Menghapus judul bawaan pandas agar tidak menumpuk di atas `plt.title(...)`.
- **`plt.show()`**: Menampilkan grafik. Terlihat jelas makin tinggi tingkat stres, sebaran kualitas tidur makin turun.

---

## SEL 6: Visualisasi Tambahan EDA (Heatmap & Bar Chart)

### 1. Heatmap Korelasi Spearman
```python
import seaborn as sns

kolom_num = [
    "Quality of Sleep", "Stress Level", "Sleep Duration",
    "Heart Rate", "Physical Activity Level", "Daily Steps",
    "Age", "Systolic", "Diastolic"
]
plt.figure(figsize=(8, 6))
sns.heatmap(df_132[kolom_num].corr(method="spearman"), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Heatmap Korelasi Spearman (n = 132)")
plt.tight_layout()
plt.show()
```
- **`import seaborn as sns`**: Library grafik statistik untuk membuat heatmap rapi.
- **`.corr(method="spearman")`**: Menghitung matriks korelasi Spearman antara semua pasangan dari 9 kolom numerik sekaligus.
- **`sns.heatmap(...)`**:
  - `annot=True`: menampilkan angka korelasi di dalam setiap kotak.
  - `fmt=".2f"`: menampilkan 2 angka desimal.
  - `cmap="coolwarm"`: merah untuk korelasi positif, biru untuk korelasi negatif (makin pekat makin kuat).
- **`plt.tight_layout()`**: Merapikan margin supaya label sumbu tidak terpotong.

### 2. Bar Chart Rata-Rata `Quality of Sleep` per BMI
```python
rata_bmi = df_132.groupby("BMI Category")["Quality of Sleep"].mean().sort_values(ascending=False)
rata_bmi.plot(kind="bar", color=["#4c72b0", "#dd8452", "#c44e52"], figsize=(6, 4))
plt.title("Rata-rata Quality of Sleep per Kategori BMI (n = 132)")
plt.xlabel("BMI Category")
plt.ylabel("Rata-rata Quality of Sleep")
plt.xticks(rotation=0)
plt.ylim(0, 10)
plt.show()
```
- **`.groupby(...)["Quality of Sleep"].mean().sort_values(ascending=False)`**: Menghitung rata-rata kualitas tidur tiap kategori BMI lalu mengurutkannya dari tertinggi ke terendah.
- **`kind="bar"`**: Diagram batang vertikal.
- **`plt.xticks(rotation=0)`**: Menjaga label `Normal / Overweight / Obese` tetap tegak (tidak miring).
- **`plt.ylim(0, 10)`**: Menetapkan skala sumbu Y dari 0 sampai 10 agar perbandingan antar batang jujur dan tidak melebih-lebihkan selisih.

### 3. Horizontal Bar Chart Rata-Rata `Quality of Sleep` per Pekerjaan
```python
rata_occ = df_132.groupby("Occupation")["Quality of Sleep"].mean().sort_values()
rata_occ.plot(kind="barh", color="#4c72b0", figsize=(7, 5))
plt.title("Rata-rata Quality of Sleep per Pekerjaan (n = 132)")
plt.xlabel("Rata-rata Quality of Sleep")
plt.ylabel("Pekerjaan")
plt.xlim(0, 10)
plt.show()
```
- **`kind="barh"`**: Diagram batang horizontal (mendatar), supaya nama profesi yang panjang (seperti *Sales Representative*, *Software Engineer*) terbaca jelas tanpa saling bertabrakan.
- **`.sort_values()`**: Mengurutkan dari kecil ke besar agar profesi dengan kualitas tidur tertinggi (`Engineer` = 8,14) berada di posisi paling atas.
- **`plt.xlim(0, 10)`**: Menetapkan skala sumbu X dari 0 sampai 10.

---

## SEL 7: Seleksi Fitur, Target 3 Kelas, Deduplikasi Tahap 2 (`132 → 77`), & Encoding

*(Posisi di flowchart `revisi (1).png`: Tahap 3.1, 3.2, dan 3.3)*

### Apa & Bagaimana Cara Kerjanya?
Tujuan sel ini adalah membentuk tabel fitur input **`X`** dan label target **`y`** yang **100% angka**, **bebas *target leakage***, dan **bebas baris kembar** sebelum masuk ke pemodelan Decision Tree CART.

### 1. Membuang Kolom yang Tidak Dipakai Model
```python
df_model = df_132.drop(
    columns=["Person ID", "Sleep Disorder", "Sleep Duration", "Has_Disorder"]
).copy()
```
- **`Person ID`**: hanya nomor identitas, tidak bermakna untuk prediksi.
- **`Sleep Disorder`** & **`Has_Disorder`**: keduanya adalah *outcome* kondisi gangguan tidur (dan kolom bantu EDA dari Sel 4), bukan faktor gaya hidup — wajib dibuang agar tidak terjadi *target leakage*.
- **`Sleep Duration`**: dikeluarkan karena korelasinya terlalu dekat dengan target ($\rho = 0{,}876$), sehingga model benar-benar memprediksi kualitas tidur dari stres, aktivitas fisik, indikator kesehatan, dan demografi.

### 2. Mengubah `Quality of Sleep` Menjadi 3 Kelas Target
```python
df_model["Target"] = pd.cut(
    df_model["Quality of Sleep"],
    bins=[0, 6, 7, 10],
    labels=["Rendah", "Sedang", "Tinggi"]
)
df_model = df_model.drop(columns=["Quality of Sleep"])
```
- **`pd.cut(..., bins=[0, 6, 7, 10], labels=...)`**: memecah skor numerik 4–9 menjadi 3 kelas ordinal:
  - `(0, 6]` ($\le 6$) $\to$ **`Rendah`**
  - `(6, 7]` ($= 7$) $\to$ **`Sedang`**
  - `(7, 10]` ($\ge 8$) $\to$ **`Tinggi`**
- **`drop(columns=["Quality of Sleep"])`**: kolom skor asli dibuang setelah label `Target` terbentuk supaya tidak ikut masuk ke fitur input `X`.

### 3. Deduplikasi Tahap 2 (`132 → 77 baris`)
```python
df_77 = df_model.drop_duplicates().reset_index(drop=True)
print("Jumlah baris setelah deduplikasi tahap 2:", len(df_77))
print("\nSebaran kelas target (n=77):")
print(df_77["Target"].value_counts())
```
- Setelah `Sleep Duration` dan `Sleep Disorder` dibuang, beberapa baris yang sebelumnya hanya berbeda di dua kolom tersebut menjadi identik pada kolom sisanya.
- **`.drop_duplicates()`** membuang pengulangan baru tersebut agar 0% profil kembar bisa bocor antara data latih dan data uji.
- **Makna output**: tersisa **77 baris unik** dengan sebaran **`Tinggi`: 34**, **`Rendah`: 25**, dan **`Sedang`: 18**.

### 4. Encoding Variabel Kategorik & Pisahkan `X` dan `y`
```python
df_enc = df_77.copy()
df_enc["BMI Category"] = df_enc["BMI Category"].map({"Normal": 0, "Overweight": 1, "Obese": 2})
df_enc = pd.get_dummies(df_enc, columns=["Gender", "Occupation"], dtype=int)

X = df_enc.drop(columns=["Target"])
y = df_enc["Target"]
```
- **Ordinal Encoding (`BMI Category`)**: dipetakan menjadi `0, 1, 2` karena BMI memiliki urutan tingkatan (`Normal < Overweight < Obese`).
- **One-Hot Encoding (`Gender`, `Occupation`)**: menggunakan `pd.get_dummies(..., dtype=int)` karena jenis kelamin dan profesi **tidak punya urutan**. Setiap kategori menjadi kolom biner `0/1` sendiri (`Occupation_Doctor`, `Occupation_Nurse`, dst.).
- **Tanpa normalisasi/standardisasi**: Decision Tree CART bekerja dengan aturan ambang batas (`<=` / `>`), sehingga tidak sensitif terhadap perbedaan skala angka.
- **Makna output**: `X` berukuran **`(77, 21)`** (8 fitur angka/ordinal + 2 kolom Gender + 11 kolom Occupation).

---

## SEL 8: Definisi Mesin Optimasi Simulated Annealing (SA) + Validasi Internal

*(Posisi di flowchart `revisi (1).png`: Tahap 3.5 sampai 3.9 — di sel ini kita membangun fungsinya, belum mengeksekusinya)*

### Apa & Bagaimana Cara Kerjanya?
Sel ini mendefinisikan **ruang pencarian hyperparameter CART** dan **algoritma Simulated Annealing (SA)** untuk mencari kombinasi hyperparameter + nilai *post-pruning* (`ccp_alpha`) terbaik menggunakan validasi silang internal (**Inner CV**) di dalam **data latih saja**, tanpa menyentuh data uji.

### 1. Ruang Pencarian Parameter (`SPACE`)
```python
SPACE = {
    "criterion": ["gini", "entropy"],
    "max_depth": [2, 3, 4, 5, 6, 8, None],
    "min_samples_split": [2, 3, 4, 5, 6, 8],
    "min_samples_leaf": [1, 2, 3, 4, 5],
    "ccp_alpha": [0.0, 0.005, 0.01, 0.015, 0.02, 0.03, 0.05]
}
```
- **`criterion`**: ukuran ketidakmurnian node (*Gini* atau *Entropy*, materi Week 10).
- **`max_depth`**, **`min_samples_split`**, **`min_samples_leaf`**: parameter *pre-pruning* untuk mengendalikan pertumbuhan pohon.
- **`ccp_alpha`**: parameter **Cost-Complexity Post-Pruning** (materi Week 11) — makin besar nilainya, makin banyak cabang kecil yang dipangkas setelah pohon tumbuh penuh untuk mengurangi *overfitting*.

### 2. Fungsi Penilai Internal (`hitung_skor_cv`)
```python
def hitung_skor_cv(X_tr, y_tr, params, seed=42):
    model = DecisionTreeClassifier(
        **params, class_weight="balanced", random_state=seed
    )
    inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    skor = cross_val_score(model, X_tr, y_tr, cv=inner_cv, scoring="f1_macro")
    return skor.mean()
```
- **`**params`**: membongkar isi kamus `params` menjadi argumen untuk `DecisionTreeClassifier`.
- **`class_weight="balanced"`**: memberi bobot lebih besar ke kelas yang jumlahnya lebih sedikit (`Sedang`, n=18) agar model tidak bias ke kelas terbanyak (`Tinggi`).
- **`StratifiedKFold(n_splits=3)`** & **`scoring="f1_macro"`**: menghitung rata-rata **Macro F1** pada 3 lipatan validasi di dalam **data latih saja**. Dipilih 3-fold karena jumlah kelas `Sedang` di data latih hanya ~14 data, sehingga tiap lipatan tetap punya ~4–5 sampel `Sedang`.

### 3. Operator Tetangga (`usulkan_tetangga`)
```python
def usulkan_tetangga(params, rng):
    baru = params.copy()
    kunci = rng.choice(list(SPACE.keys()))
    baru[kunci] = rng.choice(SPACE[kunci])
    return baru
```
- Menyalin konfigurasi parameter saat ini, lalu mengubah **1 parameter secara acak** untuk menghasilkan kandidat tetangga (*neighbour move*) yang akan diuji pada iterasi SA berikutnya.

### 4. Algoritma Utama `simulated_annealing(...)` (Materi Week 1)
```python
def simulated_annealing(X_tr, y_tr, T_awal=1.0, T_akhir=0.01, alpha=0.92, max_iter=60, seed=42):
    rng = random.Random(seed)
    current = {k: rng.choice(v) for k, v in SPACE.items()}
    current_score = hitung_skor_cv(X_tr, y_tr, current, seed)
    best = current.copy()
    best_score = current_score
    T = T_awal
    riwayat_best = [best_score]
```
- **Inisialisasi**: memilih 1 setelan parameter awal acak (`current`), menghitung skor Macro F1 awalnya (`current_score`) sebagai pembanding iterasi pertama, menyimpannya ke `best` (rekor terbaik), dan memasang suhu awal `T = 1.0`.
```python
    for _ in range(max_iter):
        if T <= T_akhir:
            break
        kandidat = usulkan_tetangga(current, rng)
        kandidat_score = hitung_skor_cv(X_tr, y_tr, kandidat, seed)
        delta = kandidat_score - current_score
        if delta > 0 or rng.random() < math.exp(delta / T):
            current = kandidat
            current_score = kandidat_score
        if current_score > best_score:
            best = current.copy()
            best_score = current_score
        riwayat_best.append(best_score)
        T = T * alpha
```
- **Selisih `delta = kandidat_score - current_score`**: karena kita **memaksimalkan** Macro F1, `delta > 0` berarti kandidat lebih baik.
- **Aturan Penerimaan Boltzmann**:
  - Jika `delta > 0` $\to$ kandidat langsung diterima.
  - Jika `delta <= 0` (lebih buruk) $\to$ tetap bisa diterima dengan peluang $P = \exp(\Delta / T)$. Saat suhu `T` tinggi di awal, peluang menerima langkah buruk masih cukup besar untuk **keluar dari *local optimum* (eksplorasi)**. Saat suhu terus didinginkan (`T = T * 0.92`), peluang tersebut menyusut sehingga pencarian fokus menyempurnakan solusi terbaik (**eksploitasi**).
- **Pelacakan `best` terpisah dari `current`**: menjamin rekor konfigurasi terbaik sepanjang seluruh iterasi tidak pernah hilang walau `current` sesekali menerima solusi lebih buruk.

---

## SEL 9: Eksekusi *Outer Loop* (*Repeated Stratified 5-Fold CV*), Evaluasi, & Confusion Matrix

*(Posisi di flowchart `revisi (1).png`: Tahap 3.4, 3.10, dan seluruh Tahap 4)*

### Apa & Bagaimana Cara Kerjanya?
Sel ini menjalankan evaluasi jujur bebas *data leakage* sebanyak **25 kali pengujian** (`5 lipatan × 5 pengulangan`) menggunakan skema **Nested Cross-Validation**:
- ***Outer loop*** (`RepeatedStratifiedKFold(5, 5)`): membagi 77 data menjadi data latih (~61 baris) dan data uji (~16 baris) sambil menjaga proporsi 3 kelas tetap sama di setiap lipatan.
- ***Inner loop*** (`simulated_annealing` + 3-Fold CV): berjalan **hanya di dalam data latih** (~61 baris), sedangkan data uji disegel sampai model final selesai dilatih ulang.

### 1. Empat Langkah di Setiap Lipatan (`for i, (train_idx, test_idx) in ...`)
1. **A. Majority Baseline (`DummyClassifier(strategy="most_frequent")`)**:
   - Model pembanding bawah wajib (materi Week 7) yang selalu menebak kelas terbanyak (`Tinggi`).
2. **B. Optimasi Simulated Annealing**:
   - Memanggil `simulated_annealing(X_train, y_train, seed=42 + i)` untuk mendapatkan `best_p`. Riwayat konvergensi lipatan pertama (`i == 0`) disimpan di `contoh_riwayat_sa` untuk divisualisasikan nanti.
3. **C. Latih Ulang Model Final (`model_final.fit(X_train, y_train)`)**:
   - Melatih **1 pohon Decision Tree CART** pada **seluruh porsi data latih** menggunakan `**best_p`, `class_weight="balanced"`, dan `ccp_alpha` terbaik hasil SA.
4. **D. Evaluasi pada Data Uji**:
   - Memprediksi `X_test`, lalu mencatat `Accuracy`, `Precision (macro)`, `Recall (macro)`, `Macro F1`, jumlah daun (`get_n_leaves()`), dan menambahkan *confusion matrix* ke `cm_total` (total = $77 \times 5 = 385$ prediksi uji).

### 2. Agregasi & Makna Output Nyata
- **Majority Baseline**: Accuracy **`0,442 ± 0,025`** | Macro F1 **`0,204 ± 0,008`** (sangat rendah karena kelas `Rendah` dan `Sedang` tidak pernah ditebak).
- **CART + Post-Pruning + SA**:
  - **Accuracy**: **`0,802 ± 0,104`** (+36% di atas baseline).
  - **Precision (Macro)**: **`0,816 ± 0,085`**.
  - **Recall (Macro)**: **`0,805 ± 0,105`**.
  - **Macro F1**: **`0,785 ± 0,107`** (melonjak hampir 4× lipat dibanding baseline `0,204`).
  - **Rata-rata Leaf**: **`8,40 ± 2,06`** — menunjukkan pohon keputusan tetap ringkas dan tidak berlebihan (*overfit*).
- **Simpangan baku (`± 0,10`)**: wajar pada dataset kecil (77 baris, ~15 sampel uji per lipatan), dan menjadi bukti kuantitatif dari keterbatasan jumlah data yang dibahas pada Step 1 Pertanyaan 6.
- **Confusion Matrix Agregat (`sns.heatmap(cm_total, ...)`)**: memperlihatkan seberapa sering tiap kelas (`Rendah`, `Sedang`, `Tinggi`) ditebak benar (diagonal utama) dan di kelas mana kesalahan paling sering terjadi.



## Panduan Presentasi: Cerita Besar & Cara Baca Semua Tabel/Grafik (Sel 1 – Sel 9)

### Gambaran Besar (Versi Bahasa Sehari-hari)
Bayangkan kamu menjadi peneliti yang mendapat **1 berkas survei berisi 374 orang**:
1. **Sel 1 – Sel 6 (Tahap Detektif Data)**: Merapikan data berantakan, membuang lembar fotokopian kembar, lalu mencari petunjuk ilmiah faktor gaya hidup & kesehatan apa yang paling berkaitan dengan kondisi tidur.
2. **Sel 7 – Sel 9 (Tahap Melatih & Menguji AI)**: Melatih **AI Pohon Keputusan (Decision Tree CART)** untuk menebak kualitas tidur seseorang (`Rendah / Sedang / Tinggi`) dari stres, aktivitas fisik, dan indikator kesehatan — dibantu **Simulated Annealing** mencari setelan terbaik + **Post-Pruning** agar pohon ringkas, lalu diuji **25 kali** (*Repeated Stratified 5-Fold × 5 Ulang*) secara jujur.

### Cara Baca Setiap Tabel & Output Saat Demo
1. **Sel 1 & 2 (`Ukuran`, `Cek nilai kosong`, `BMI`)**:
   - `(374, 13)` = 374 responden, 13 kolom; semua kolom `0` di cek nilai kosong = **tidak ada missing value**.
   - `BMI` rapi menjadi 3 kategori (`Normal: 216`, `Overweight: 148`, `Obese: 10`), dan `"126/83"` berubah jadi angka `Systolic = 126` & `Diastolic = 83`.
2. **Sel 3 (Deduplikasi Tahap 1)**:
   - `374 → 242 dihapus → 132 unik`. Kalimat presentasi: *"242 baris ternyata pengulangan identik, sehingga kami sisakan 132 profil unik untuk EDA agar tidak bias."*
3. **Sel 4 (Tabel Korelasi & Ringkasan Kelompok, `n = 132`)**:
   - **Korelasi (`-1` s.d. `+1`)**: makin dekat ke `1`/`-1` makin kuat, makin dekat ke `0` makin lemah. Tanda `-` = berlawanan arah (stres naik $\to$ kualitas tidur turun, $\rho = -0{,}901$); tanda `+` = searah (durasi naik $\to$ kualitas naik, $\rho = +0{,}876$).
   - **Ringkasan BMI & Pekerjaan**: baca per baris kiri ke kanan (`jumlah`, `rata_durasi`, `rata_kualitas`, `persen_gangguan`). Sorot kontras: `Obese` **100%** gangguan tidur vs `Normal` **20,55%**; `Doctor` & `Nurse` durasi tidur mirip (`7,05` vs `6,97` jam), tapi gangguan tidur `Nurse` **68,97%** vs `Doctor` **20,83%**.
4. **Sel 5 & 6 (Uji Statistik & Grafik)**:
   - **Mann-Whitney & Chi-Square**: fokus ke **`p-value`**. Jika **`p < 0,05`** $\to$ berbeda/berkaitan secara **signifikan** (nyata, bukan kebetulan). Pada durasi 6–7 jam (`n=55`), `Systolic` (`p=0,0001`), `Diastolic` (`p=0,0002`), dan `Age` (`p=0,0270`) signifikan; Chi-Square BMI vs gangguan tidur sangat signifikan (`p=0,000000`).
   - **Boxplot**: garis tengah di dalam kotak = median; makin ke kanan (stres naik), kotak makin turun (kualitas tidur turun).
   - **Heatmap**: merah tua = positif kuat (`+1`), biru tua = negatif kuat (`-1`), warna pucat = lemah (`0`).
5. **Sel 7 (`df_77` & `X.head()`)**:
   - Tersisa **77 orang unik** (`Tinggi: 34`, `Rendah: 25`, `Sedang: 18`) dan **21 kolom angka** (1 baris = 1 orang; `BMI` bernilai `0/1/2`; kolom `Gender_*` & `Occupation_*` bernilai `1` jika sesuai, `0` jika bukan).
6. **Sel 9 (Tabel Metrik Evaluasi & Confusion Matrix)**:
   - **Tanda `±`**: rata-rata ± simpangan baku dari **25 kali ujian** (5 fold × 5 ulang).
   - **Majority Baseline (`Acc 44,2%`, `Macro F1 20,4%`)**: batas bawah tebakan asal (selalu menebak `Tinggi`). Model kita (`Acc 80,2%`, `Macro F1 78,5%`) menang telak.
   - **Accuracy (`80,2%`)**: total persentase tebakan benar.
   - **Precision (`81,6%`)**: ketepatan saat AI menebak suatu kelas (minim salah tuduh).
   - **Recall (`80,5%`)**: kemampuan AI menangkap seluruh anggota asli suatu kelas (minim terlewat).
   - **Macro F1 (`78,5%`)**: gabungan seimbang Precision & Recall yang memberi bobot setara pada 3 kelas (`Rendah`, `Sedang`, `Tinggi`) sehingga adil untuk kelas minoritas `Sedang`.
   - **Rata-rata Leaf (`8,40`)**: pohon hanya memiliki ~8 daun/aturan IF–THEN $\to$ ringkas dan tidak *overfit*.
   - **Confusion Matrix (3×3)**: sumbu kiri = kelas **Aktual**, sumbu bawah = **Prediksi** AI. Kotak **diagonal utama** (kiri-atas ke kanan-bawah) = tebakan **BENAR**; kotak di luar diagonal = tebakan **SALAH** (total semua 9 kotak = $77 \times 5 = 385$ prediksi uji).
