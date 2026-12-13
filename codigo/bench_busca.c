/*
 * bench_busca.c
 * ----------------------------------------------------------------------------
 * Experimento: relacao entre o tamanho do texto (MB) e o tempo de busca de um
 * padrao de 16 caracteres, comparando os algoritmos:
 *   - Forca bruta (Naive)
 *   - Boyer-Moore-Horspool (BMH)
 *
 * O programa gera um texto aleatorio com duas ocorrencias plantadas do padrao,
 * mede o tempo de cada busca com relogio de alta resolucao e grava os dados
 * brutos em CSV. Os tamanhos sao intercalados entre as repeticoes (ordem
 * aleatoria diferente em cada passagem) para reduzir o efeito de deriva
 * termica e de interrupcoes do sistema operacional.
 *
 * Compilacao (GCC/MinGW):
 *   gcc -O2 -std=c11 -Wall -Wextra -o bench_busca.exe bench_busca.c
 *
 * Execucao:
 *   ./bench_busca.exe ../dados/medicoes.csv ../dados/metadados_benchmark.txt
 *
 * Autor: Icaro Rafael dos Santos Silva
 * Disciplina: Estatistica e Probabilidade para Computacao - 2026.2
 * ----------------------------------------------------------------------------
 */

#define _POSIX_C_SOURCE 199309L

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

#ifdef _WIN32
#include <windows.h>
#endif

/* ----------------------------- Configuracao ------------------------------ */

#define TAM_PADRAO      16u          /* comprimento do padrao (bytes)      */
#define REPETICOES      12           /* repeticoes por nivel de tamanho    */
#define NUM_NIVEIS      15           /* quantidade de tamanhos de texto    */
#define SEMENTE_TEXTO   0x9E3779B97F4A7C15ULL
#define SEMENTE_PADRAO  0x123456789ABCDEFULL
#define SEMENTE_ORDEM   0xC0FFEE123456789ULL

/* 2, 4, 6, ..., 30 MB */
static const size_t TAMANHOS_MB[NUM_NIVEIS] = {
    2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30
};

/* Impede que o compilador elimine as buscas por nao haver uso do resultado. */
static volatile unsigned long long soma_global = 0;

/* ------------------------------- Relogio --------------------------------- */

#ifdef _WIN32
static LARGE_INTEGER frequencia_relogio;

static void inicializar_relogio(void)
{
    QueryPerformanceFrequency(&frequencia_relogio);
}

static double agora_segundos(void)
{
    LARGE_INTEGER contador;
    QueryPerformanceCounter(&contador);
    return (double)contador.QuadPart / (double)frequencia_relogio.QuadPart;
}
#else
static void inicializar_relogio(void) { }

static double agora_segundos(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1.0e9;
}
#endif

/* --------------------------- Gerador aleatorio --------------------------- */

static uint64_t estado_rng;

static inline uint64_t rng_proximo(void)
{
    uint64_t x = estado_rng;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    estado_rng = x;
    return x * 2685821657736338717ULL;
}

static void gerar_texto(char *texto, size_t n, uint64_t semente)
{
    estado_rng = semente ? semente : 1ULL;
    for (size_t i = 0; i < n; i++) {
        texto[i] = (char)('a' + (int)((rng_proximo() >> 33) % 26u));
    }
    texto[n] = '\0';
}

static void gerar_padrao(char *padrao, size_t m)
{
    estado_rng = SEMENTE_PADRAO;
    for (size_t i = 0; i < m; i++) {
        padrao[i] = (char)('a' + (int)((rng_proximo() >> 33) % 26u));
    }
}

/* Embaralha a ordem dos niveis em cada passagem (Fisher-Yates). */
static void embaralhar_ordem(int *ordem, int k, uint64_t semente)
{
    estado_rng = semente ? semente : 1ULL;
    for (int i = k - 1; i > 0; i--) {
        int j = (int)(rng_proximo() % (uint64_t)(i + 1));
        int tmp = ordem[i];
        ordem[i] = ordem[j];
        ordem[j] = tmp;
    }
}

/* ---------------------------- Busca Naive -------------------------------- */

static unsigned long long busca_naive(const char *texto, size_t n,
                                      const char *padrao, size_t m)
{
    unsigned long long ocorrencias = 0;
    if (m == 0 || m > n) return 0;

    for (size_t i = 0; i <= n - m; i++) {
        size_t j = 0;
        while (j < m && texto[i + j] == padrao[j]) {
            j++;
        }
        if (j == m) {
            ocorrencias++;
        }
    }
    return ocorrencias;
}

/* ------------------------ Boyer-Moore-Horspool --------------------------- */

static void construir_tabela_salto(const char *padrao, size_t m,
                                   size_t salto[256])
{
    for (size_t c = 0; c < 256; c++) {
        salto[c] = m;
    }
    for (size_t i = 0; i + 1 < m; i++) {
        salto[(unsigned char)padrao[i]] = m - 1 - i;
    }
}

static unsigned long long busca_bmh(const char *texto, size_t n,
                                    const char *padrao, size_t m)
{
    unsigned long long ocorrencias = 0;
    if (m == 0 || m > n) return 0;

    size_t salto[256];
    construir_tabela_salto(padrao, m, salto);

    size_t i = 0;
    while (i <= n - m) {
        size_t j = m - 1;
        while (j > 0 && texto[i + j] == padrao[j]) {
            j--;
        }
        if (texto[i + j] == padrao[j]) {
            ocorrencias++;
        }
        i += salto[(unsigned char)texto[i + m - 1]];
    }
    return ocorrencias;
}

/* -------------------------------- Saida ---------------------------------- */

static void gravar_metadados(const char *caminho,
                             const char *arquivo_csv,
                             const char *padrao)
{
    FILE *f = fopen(caminho, "w");
    if (f == NULL) {
        fprintf(stderr, "Aviso: nao foi possivel criar %s\n", caminho);
        return;
    }

    time_t agora = time(NULL);
    struct tm *tm_local = localtime(&agora);
    char data_hora[64] = "desconhecida";
    if (tm_local != NULL) {
        strftime(data_hora, sizeof(data_hora), "%d/%m/%Y %H:%M:%S", tm_local);
    }

    const char *proc = getenv("PROCESSOR_IDENTIFIER");
    const char *nproc = getenv("NUMBER_OF_PROCESSORS");

    fprintf(f, "EXPERIMENTO\n");
    fprintf(f, "Tema: tamanho do texto x tempo de busca de padrao (Naive vs BMH)\n");
    fprintf(f, "Arquivo de dados: %s\n", arquivo_csv);
    fprintf(f, "Data e hora de execucao: %s\n", data_hora);
    fprintf(f, "Compilador: GCC %d.%d.%d\n",
            __GNUC__, __GNUC_MINOR__, __GNUC_PATCHLEVEL__);
    fprintf(f, "Data de compilacao: %s %s\n", __DATE__, __TIME__);
    fprintf(f, "Sistema: Windows (MinGW-w64) / 64 bits\n");
    fprintf(f, "Processador: %s\n", proc ? proc : "nao informado");
    fprintf(f, "Numero de processadores logicos: %s\n", nproc ? nproc : "nao informado");
    fprintf(f, "Prioridade do processo: alta (HIGH_PRIORITY_CLASS)\n");
    fprintf(f, "Padrao: %s (%u bytes)\n", padrao, TAM_PADRAO);
    fprintf(f, "Repeticoes por nivel: %d\n", REPETICOES);
    fprintf(f, "Niveis de tamanho (MB):");
    for (int i = 0; i < NUM_NIVEIS; i++) {
        fprintf(f, " %zu", TAMANHOS_MB[i]);
    }
    fprintf(f, "\nSemente do texto: 0x%016llX (combinada com o tamanho)\n",
            (unsigned long long)SEMENTE_TEXTO);
    fprintf(f, "Semente do padrao: 0x%016llX\n",
            (unsigned long long)SEMENTE_PADRAO);
    fprintf(f, "Semente da ordem dos ensaios: 0x%016llX\n",
            (unsigned long long)SEMENTE_ORDEM);
    fprintf(f, "Ocorrencias plantadas: 2 (posicoes n/4 e 3n/4)\n");
    fprintf(f, "Ordem dos ensaios: niveis intercalados; ordem aleatoria por passagem\n");
    fprintf(f, "Ordem dos algoritmos: alternada (AB/BA) dentro de cada nivel\n");
    fprintf(f, "Aquecimento: 1 execucao de cada algoritmo em cada nivel (nao cronometrada)\n");
    fprintf(f, "Unidade de tempo: milissegundos (QPC no Windows)\n");

    fclose(f);
}

/* --------------------------------- Main ---------------------------------- */

int main(int argc, char *argv[])
{
    const char *arquivo_csv = (argc > 1) ? argv[1] : "dados/medicoes.csv";
    const char *arquivo_meta = (argc > 2) ? argv[2] : "dados/metadados_benchmark.txt";

#ifdef _WIN32
    SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);
#endif

    char padrao[TAM_PADRAO + 1];
    gerar_padrao(padrao, TAM_PADRAO);
    padrao[TAM_PADRAO] = '\0';

    printf("Padrao de busca: \"%s\" (%u bytes)\n", padrao, TAM_PADRAO);

    /* Aloca e prepara um texto para cada nivel. */
    char *textos[NUM_NIVEIS];
    size_t tamanhos_bytes[NUM_NIVEIS];

    for (int nivel = 0; nivel < NUM_NIVEIS; nivel++) {
        size_t n = TAMANHOS_MB[nivel] * 1024u * 1024u;
        tamanhos_bytes[nivel] = n;

        textos[nivel] = (char *)malloc(n + 1);
        if (textos[nivel] == NULL) {
            fprintf(stderr, "Erro: memoria insuficiente para %zu MB\n",
                    TAMANHOS_MB[nivel]);
            for (int k = 0; k < nivel; k++) free(textos[k]);
            return 1;
        }

        gerar_texto(textos[nivel], n, SEMENTE_TEXTO ^ (uint64_t)n);
        memcpy(textos[nivel] + n / 4, padrao, TAM_PADRAO);
        memcpy(textos[nivel] + (3 * n) / 4, padrao, TAM_PADRAO);
    }

    /* Aquecimento global. */
    for (int nivel = 0; nivel < NUM_NIVEIS; nivel++) {
        soma_global += busca_naive(textos[nivel], tamanhos_bytes[nivel],
                                   padrao, TAM_PADRAO);
        soma_global += busca_bmh(textos[nivel], tamanhos_bytes[nivel],
                                 padrao, TAM_PADRAO);
    }

    FILE *csv = fopen(arquivo_csv, "w");
    if (csv == NULL) {
        fprintf(stderr, "Erro: nao foi possivel criar %s\n", arquivo_csv);
        for (int k = 0; k < NUM_NIVEIS; k++) free(textos[k]);
        return 1;
    }
    fprintf(csv, "tamanho_bytes,tamanho_mb,repeticao,algoritmo,tempo_ms,ocorrencias\n");

    inicializar_relogio();

    int ordem[NUM_NIVEIS];
    for (int nivel = 0; nivel < NUM_NIVEIS; nivel++) ordem[nivel] = nivel;

    for (int rep = 0; rep < REPETICOES; rep++) {
        embaralhar_ordem(ordem, NUM_NIVEIS, SEMENTE_ORDEM + (uint64_t)rep);

        for (int pos = 0; pos < NUM_NIVEIS; pos++) {
            int nivel = ordem[pos];
            size_t n = tamanhos_bytes[nivel];
            char *texto = textos[nivel];
            unsigned long long oc_naive, oc_bmh;
            double t0, t1, tempo_naive, tempo_bmh;

            /* Alterna a ordem dos algoritmos para reduzir vies de cache. */
            if ((rep + nivel) % 2 == 0) {
                t0 = agora_segundos();
                oc_naive = busca_naive(texto, n, padrao, TAM_PADRAO);
                t1 = agora_segundos();
                tempo_naive = (t1 - t0) * 1000.0;

                t0 = agora_segundos();
                oc_bmh = busca_bmh(texto, n, padrao, TAM_PADRAO);
                t1 = agora_segundos();
                tempo_bmh = (t1 - t0) * 1000.0;
            } else {
                t0 = agora_segundos();
                oc_bmh = busca_bmh(texto, n, padrao, TAM_PADRAO);
                t1 = agora_segundos();
                tempo_bmh = (t1 - t0) * 1000.0;

                t0 = agora_segundos();
                oc_naive = busca_naive(texto, n, padrao, TAM_PADRAO);
                t1 = agora_segundos();
                tempo_naive = (t1 - t0) * 1000.0;
            }

            soma_global += oc_naive + oc_bmh;

            if (oc_naive != oc_bmh) {
                fprintf(stderr,
                        "ERRO de consistencia em %zu MB, repeticao %d: "
                        "Naive=%llu, BMH=%llu\n",
                        TAMANHOS_MB[nivel], rep + 1, oc_naive, oc_bmh);
                fclose(csv);
                for (int k = 0; k < NUM_NIVEIS; k++) free(textos[k]);
                return 2;
            }

            fprintf(csv, "%zu,%zu,%d,Naive,%.6f,%llu\n",
                    n, TAMANHOS_MB[nivel], rep + 1, tempo_naive, oc_naive);
            fprintf(csv, "%zu,%zu,%d,BMH,%.6f,%llu\n",
                    n, TAMANHOS_MB[nivel], rep + 1, tempo_bmh, oc_bmh);
        }

        printf("Passagem %2d/%d concluida\n", rep + 1, REPETICOES);
    }

    fclose(csv);
    gravar_metadados(arquivo_meta, arquivo_csv, padrao);

    for (int k = 0; k < NUM_NIVEIS; k++) free(textos[k]);

    printf("Dados gravados em: %s\n", arquivo_csv);
    printf("Metadados em: %s\n", arquivo_meta);
    printf("Soma de controle (sink): %llu\n", soma_global);

    return 0;
}
