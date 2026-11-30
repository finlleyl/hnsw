package hnsw_test

import (
	"fmt"
	"log"
	"os"
	"strings"
	"testing"

	"github.com/finlleyl/hnsw"
)

func Example() {
	// readme:start
	ix, err := hnsw.New[string](3, hnsw.Options{})
	if err != nil {
		log.Fatal(err)
	}
	if err := ix.Add("first", []float32{1, 0, 0}); err != nil {
		log.Fatal(err)
	}
	if err := ix.Add("second", []float32{0, 1, 0}); err != nil {
		log.Fatal(err)
	}

	results, err := ix.Search([]float32{1, 0, 0}, 1, hnsw.SearchOptions{})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("%s %.1f\n", results[0].Key, results[0].Distance)
	// readme:end

	// Output: first 0.0
}

func TestREADMEExample(t *testing.T) {
	got := markedSection(t, "README.md", "<!-- readme:start -->", "<!-- readme:end -->")
	got = strings.TrimSuffix(strings.TrimPrefix(got, "```go\n"), "\n```")
	want := markedSection(t, "example_test.go", "// readme:start", "// readme:end")
	want = strings.ReplaceAll(want, "\n\t", "\n")
	if got != want {
		t.Fatalf("README example differs from example_test.go\nREADME:\n%s\n\nExample:\n%s", got, want)
	}
}

func markedSection(t *testing.T, path, start, end string) string {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	text := string(b)
	from := strings.Index(text, start)
	if from < 0 {
		t.Fatalf("%s: missing %q", path, start)
	}
	text = text[from+len(start):]
	to := strings.Index(text, end)
	if to < 0 {
		t.Fatalf("%s: missing %q", path, end)
	}
	return strings.TrimSpace(text[:to])
}
